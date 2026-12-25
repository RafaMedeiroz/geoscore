"""Fluxo local de ponta a ponta: landing -> lakehouse -> modelos -> artefatos do app.

    python -m geoscore.pipeline                      # cidade sintética, tudo do zero (app/data_sintetico)
    python -m geoscore.pipeline --skip-cv            # reaproveita as métricas de validação
    python -m geoscore.pipeline --skip-lake          # reaproveita o lakehouse já construído
    python -m geoscore.pipeline --source real        # usa o landing baixado por geoscore.ingest (app/data)

Etapas:
  1. LANDING    sintético: gerado aqui, no layout das fontes reais. Real: precisa já existir
                (`python -m geoscore.ingest ...`); este comando não baixa nada.
  2. LAKEHOUSE  Spark + Delta Lake locais: bronze, silver (SCD2, geocodificação, H3) e gold.
  3. MODELOS    features point-in-time lidas da gold; gradient boosting e, na escala de uma
                cidade, a rede de grafos.
  4. SERVING    arquivos JSON lidos pelo app.

O estudo de validação completo (temporal, referências de uma variável, sensibilidade do rótulo,
features candidatas) fica em `geoscore.estudo`: ele reaproveita as funções daqui e grava o
resumo que este módulo anexa aos artefatos do app.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config, entorno, features, grid, scoring, synth
from .models import evaluate, gbdt, gnn

PROFILE = config.PROFILE
MIN_TRAIN_ROWS = 2000       # abaixo disso o landing é uma amostra e não vale treinar
MONTHS_PT = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
             "setembro", "outubro", "novembro", "dezembro"]
AVISOS = {
    "sintetico": "Nenhum estabelecimento, endereço ou indicador exibido é real; apenas o contorno do "
                 "município vem do IBGE.",
    "real": "Estabelecimentos da base aberta de CNPJ da Receita Federal; endereços e população do IBGE "
            "(CNEFE e Censo 2022). O Censo 2022 não publica rendimento por setor censitário: ",
}
AVISO_RENDA = {True: "a renda exibida é a do município.", False: "este recorte não usa renda."}
# Extratos do lakehouse em Parquet, lidos em pandas pela etapa de modelos.
EXTRATOS_OBRIGATORIOS = ("painel.parquet", "treino_base.parquet", "contexto.parquet", "estabelecimentos.parquet")
ESTAB_COLS = ["cnpj", "h3", "setor", "data_inicio_atividade", "situacao_codigo", "situacao_cadastral",
              "data_situacao_cadastral", "encerrada", "geocode_qualidade"]
SEGMENTO_COLS = ["h3", "segmento", "mes", "aberturas", "baixas", "nascimento_aberturas", "nascimento_baixas",
                 "aberturas_falharam_24m"]


def paths(source: str) -> dict[str, Path]:
    tag = source if PROFILE.key == "demo" else PROFILE.key
    return {"landing": config.DATA_DIR / f"landing_{tag}", "lake": config.DATA_DIR / f"lake_{tag}",
            "ml": config.DATA_DIR / f"ml_{tag}"}


def _step(msg: str) -> float:
    print(f"\n━━ {msg}", flush=True)
    return time.time()


def _done(t0: float, extra: str = "") -> None:
    print(f"   ok em {time.time() - t0:.1f}s {extra}", flush=True)


def _r(x, nd: int = 1) -> float | None:
    """Arredonda para o JSON; nulo e NaN viram None."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _fmt(v: int) -> str:
    """Inteiro com ponto de milhar, como se escreve em português."""
    return f"{v:,}".replace(",", ".")


# ------------------------------------------------------------------------------ landing e lakehouse
def stage_landing(source: str, P: dict) -> None:
    if source == "real":
        if not (P["landing"] / "cnpj" / "estabelecimentos").exists():
            raise SystemExit(f"Landing real não encontrado em {P['landing']}.\n"
                             f"Rode antes:  python -m geoscore.ingest --dest {P['landing']} ...")
        print(f"   usando o landing real em {P['landing']}")
        return
    sim = synth.simulate()
    for d in (P["landing"], P["lake"]):          # cidade nova: landing e lakehouse recomeçam do zero
        shutil.rmtree(d, ignore_errors=True)
    manifest = synth.write_landing(sim, P["landing"])
    P["ml"].mkdir(parents=True, exist_ok=True)
    synth.truth_table(sim).to_parquet(P["ml"] / "verdade.parquet", index=False)
    print(f"   {len(sim['estabelecimentos']):,} estabelecimentos simulados; retratos mensais: "
          f"{', '.join(manifest['referencias'])}")


def stage_lakehouse(P: dict) -> None:
    """Roda o lakehouse e deixa em Parquet os extratos que a etapa de modelos consome."""
    from .lakehouse import run as lake_run  # importa o Spark só quando esta etapa roda
    from .lakehouse.session import local_spark

    spark = local_spark()
    try:
        lake_run.run(P["landing"], P["lake"], spark=spark)
        extract_tables(P, spark)
    finally:
        spark.stop()


def extract_tables(P: dict, spark=None) -> None:
    """Copia do lakehouse para Parquet as tabelas que a etapa de modelos lê em pandas."""
    from .lakehouse import run as lake_run
    from .lakehouse.session import local_spark

    own = spark is None
    spark = spark or local_spark()
    try:
        lake = lake_run.Lake(spark, P["lake"])
        ml = P["ml"]
        ml.mkdir(parents=True, exist_ok=True)

        def dump(layer: str, table: str, name: str, columns: list[str] | None = None) -> None:
            df = lake.read(layer, table)
            (df.select(*columns) if columns else df).toPandas().to_parquet(ml / name, index=False)

        dump("gold", "hex_setor_mes", "painel.parquet", ["h3", "setor", "mes", "aberturas", "baixas", "conc_r0"])
        dump("gold", "treino", "treino_base.parquet", ["cnpj", "h3", "setor", "mes_estado", "sobreviveu_24m"])
        dump("silver", "hex_contexto", "contexto.parquet")
        dump("silver", "estabelecimentos", "estabelecimentos.parquet", ESTAB_COLS)
        # Tabelas que só existem com certas fontes: o extrato de uma carga anterior não pode sobrar.
        optional = {("bronze", "contexto_municipio"): "municipios.parquet",
                    ("silver", "hex_perfil"): "perfil.parquet"}
        for (layer, table), name in optional.items():
            if lake.exists(layer, table):
                dump(layer, table, name)
        report = json.loads((P["lake"] / "_relatorio.json").read_text())
        if report["gold"].get("segmento_linhas"):
            dump("gold", "hex_segmento_mes", "segmentos.parquet", SEGMENTO_COLS)
        else:
            (ml / "segmentos.parquet").unlink(missing_ok=True)
    finally:
        if own:
            spark.stop()


# ------------------------------------------------------------------------------ entradas dos modelos
def load_municipios(P: dict) -> pd.DataFrame | None:
    path = P["ml"] / "municipios.parquet"
    if not path.exists():
        return None
    m = pd.read_parquet(path)
    for c in m.columns.difference(["cod_municipio", "nome"]):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    return m


def hex_context(P: dict) -> pd.DataFrame:
    """Grade do estudo com o contexto do lakehouse e um nome legível para cada hexágono."""
    lake_ctx = pd.read_parquet(P["ml"] / "contexto.parquet")
    if PROFILE.municipio_ibge:      # um município: a grade é o polígono oficial
        g = grid.build_grid()
        ctx = g.merge(lake_ctx.drop(columns=["bloco"]), on="h3", how="left")
        ctx["regiao"], ctx["regiao_desc"] = synth.describe_hexes(ctx["lat"], ctx["lon"])
        return ctx

    # Um estado: a grade são os hexágonos do painel (povoados ou com algum estabelecimento).
    cells = set(pd.read_parquet(P["ml"] / "painel.parquet", columns=["h3"])["h3"].unique())
    ctx = lake_ctx[lake_ctx["h3"].isin(cells)]
    # Um estabelecimento localizado pelo centro do CEP pode cair em um hexágono sem nenhum endereço
    # cadastrado, que por isso não tem contexto. Ele entra com população zero e herda o município
    # (e os indicadores municipais) do hexágono com contexto mais próximo.
    known = lake_ctx.set_index("h3")
    orphans = []
    for cell in sorted(cells - set(ctx["h3"])):
        donor = next((n for k in range(1, 6) for n in h3.grid_ring(cell, k) if n in known.index), None)
        if donor is None:
            continue
        row = known.loc[donor].to_dict()
        row.update(h3=cell, bloco=h3.cell_to_parent(cell, config.CV_BLOCK_RES), populacao=0.0, domicilios=0,
                   enderecos_nao_residenciais=0, setores_sem_censo=0)
        orphans.append(row)
    if orphans:
        ctx = pd.concat([ctx, pd.DataFrame(orphans)[ctx.columns]], ignore_index=True)
        print(f"   {len(orphans)} hexágonos com estabelecimento e sem endereço cadastrado: "
              "contexto herdado do vizinho")
    ctx = ctx.sort_values("h3").reset_index(drop=True)
    latlng = np.array([h3.cell_to_latlng(c) for c in ctx["h3"]])
    ctx["lat"], ctx["lon"] = latlng[:, 0], latlng[:, 1]
    mun = load_municipios(P)
    nomes = dict(zip(mun["cod_municipio"], mun["nome"])) if mun is not None else {}
    ctx["regiao"] = ctx["cod_municipio"].map(nomes).fillna("Município " + ctx["cod_municipio"].astype(str))
    # Posição relativa ao centro de massa da população do município.
    w = ctx["populacao"].clip(lower=1)
    por_municipio = w.groupby(ctx["cod_municipio"]).transform("sum")
    c_lat = (ctx["lat"] * w).groupby(ctx["cod_municipio"]).transform("sum") / por_municipio
    c_lon = (ctx["lon"] * w).groupby(ctx["cod_municipio"]).transform("sum") / por_municipio
    dist = grid.haversine_km(ctx["lat"], ctx["lon"], c_lat, c_lon)
    bearing = np.degrees(np.arctan2((ctx["lon"] - c_lon) * np.cos(np.radians(ctx["lat"])), ctx["lat"] - c_lat)) % 360
    direction = np.array(synth.DIRECTIONS)[(((bearing + 22.5) % 360) // 45).astype(int)]
    km = dist.map(lambda d: f"{d:.1f}".replace(".", ","))
    ctx["regiao_desc"] = np.where(dist < 1.0, ctx["regiao"] + " · região central",
                                  ctx["regiao"] + " · " + km + " km a " + direction + " do centro")
    return ctx


def load_estabelecimentos(P: dict) -> pd.DataFrame | None:
    """Estabelecimentos dos setores do estudo (silver), com as datas já convertidas."""
    path = P["ml"] / "estabelecimentos.parquet"
    if not path.exists():
        return None
    est = pd.read_parquet(path)
    for c in ("data_inicio_atividade", "data_situacao_cadastral"):
        est[c] = pd.to_datetime(est[c])
    return est


@dataclass
class ModelInputs:
    """Tudo que a etapa de modelos precisa, já em pandas e NumPy."""
    ctx: pd.DataFrame
    perfil: pd.DataFrame | None
    panel: features.Panel
    store: features.FeatureStore
    train: pd.DataFrame
    score_set: pd.DataFrame
    blocks: pd.Series                       # bloco espacial de cada linha de treino
    est: pd.DataFrame | None = None         # estabelecimentos do estudo (para as fontes extras)
    comercio: entorno.Comercio | None = None

    @property
    def y(self) -> np.ndarray:
        return self.train["sobreviveu_24m"].to_numpy()


def load_inputs(P: dict, candidates: bool = False) -> ModelInputs:
    """Monta painel, features, treino e escoragem a partir dos extratos em `P["ml"]`.

    As fontes extras (comércio do entorno e histórico local) só são carregadas quando alguma
    feature delas está adotada ou quando `candidates` pede as candidatas, como faz o estudo.
    """
    ctx = hex_context(P)
    perfil = pd.read_parquet(P["ml"] / "perfil.parquet") if (P["ml"] / "perfil.parquet").exists() else None
    panel = features.panel_from_gold(pd.read_parquet(P["ml"] / "painel.parquet"), ctx, perfil)
    est, comercio = load_estabelecimentos(P), None
    fontes: list[features.ExtraSource] = []
    if candidates or features.ADOPTED_GROUPS:
        if (P["ml"] / "segmentos.parquet").exists():
            comercio = entorno.comercio_from_gold(pd.read_parquet(P["ml"] / "segmentos.parquet"), panel.cells,
                                                  panel.n_months)
            fontes.append(entorno.ComercioSource(panel, comercio))
        if est is not None:
            fontes.append(entorno.HistoricoSource(panel, est))
    store = features.FeatureStore(panel, fontes)
    train = features.training_set_from_gold(pd.read_parquet(P["ml"] / "treino_base.parquet"), store, candidates)
    score_set = features.build_scoring_set(store)
    return ModelInputs(ctx=ctx, perfil=perfil, panel=panel, store=store, train=train, score_set=score_set,
                       blocks=train["hex_idx"].map(ctx["bloco"]), est=est, comercio=comercio)


def graph_inputs(inputs: ModelInputs, use_gnn: bool) -> tuple[np.ndarray | None, object]:
    """Features por nó e adjacência da rede de grafos; (None, None) quando ela não é treinada."""
    if not use_gnn:
        return None, None
    cells = inputs.panel.cells
    return features.node_features(inputs.store)[0], gnn.mean_adjacency(grid.edge_index(cells), len(cells))


# ------------------------------------------------------------------------------ avaliação
def spatial_cv(inputs: ModelInputs, node_x: np.ndarray | None, adj, truth: pd.DataFrame | None = None) -> dict:
    """Validação cruzada espacial do modelo em uso. Devolve o resumo e, em `_res`, as previsões.

    `truth` (cnpj, p_local_real) só existe em dado simulado: dá o AUC de quem conhece a
    probabilidade real do local, o teto do que qualquer modelo poderia atingir.
    """
    train, y = inputs.train, inputs.y
    res = evaluate.cross_validate(train, inputs.blocks, node_x, adj, features=inputs.store.features)
    cv: dict = {k: res[k] for k in ("gbdt", "gnn", "setor") if k in res}
    cv["gbdt_cv_aleatoria_auc"] = evaluate.random_cv_auc(train, features=inputs.store.features)
    cv["teto_auc"] = None
    if truth is not None:
        p_real = train[["cnpj"]].merge(truth, on="cnpj", how="left")["p_local_real"].to_numpy()
        cv["teto_auc"] = evaluate.metrics(y, p_real, res["folds"])["auc"]
    # Desempenho dentro de cada setor: a média geral esconde setores em que o modelo vai pior.
    cv["por_setor"] = {}
    for idx, key in enumerate(config.SECTOR_KEYS):
        m = (train["setor_idx"] == idx).to_numpy()
        ok = m.sum() >= 50 and 0 < y[m].mean() < 1
        cv["por_setor"][key] = {
            "n": int(m.sum()),
            "taxa_sobrevivencia": float(y[m].mean()) if m.any() else None,
            "auc_gbdt": float(roc_auc_score(y[m], res["oof"]["gbdt"][m])) if ok else None,
        }
    cv["n_treino"] = len(train)
    cv["taxa_sobrevivencia"] = float(y.mean())
    cv["_res"] = res
    return cv


def print_cv(cv: dict) -> None:
    teto = "n/d" if cv.get("teto_auc") is None else f"{cv['teto_auc']:.4f}"
    gnn_txt = f" | GNN {cv['gnn']['auc']:.4f}" if "gnn" in cv else " | GNN não treinada nesta escala"
    print(f"   AUC espacial  GBDT {cv['gbdt']['auc']:.4f}{gnn_txt} | só setor {cv['setor']['auc']:.4f} | teto {teto}")
    print(f"   AUC do GBDT com folds aleatórios: {cv['gbdt_cv_aleatoria_auc']:.4f}")
    for key, v in cv.get("por_setor", {}).items():
        auc = "n/d" if v["auc_gbdt"] is None else f"{v['auc_gbdt']:.4f}"
        taxa = "n/d" if v["taxa_sobrevivencia"] is None else f"{v['taxa_sobrevivencia']:.1%}"
        print(f"   {key}: {v['n']:,} aberturas, {taxa} sobrevivem 24 meses, AUC {auc}")


def evaluate_or_reuse(inputs: ModelInputs, node_x, adj, P: dict, source: str, skip_cv: bool) -> dict:
    """Métricas da validação espacial: as salvas, com `skip_cv`, ou calculadas agora e gravadas."""
    metrics_path = P["ml"] / "metricas.json"
    if skip_cv and metrics_path.exists():
        print("\n━━ Validação cruzada: reaproveitando métricas salvas")
        return json.loads(metrics_path.read_text())
    t0 = _step("Validação cruzada espacial (5 folds de blocos H3)")
    truth_path = P["ml"] / "verdade.parquet"
    truth = pd.read_parquet(truth_path) if truth_path.exists() and source == "sintetico" else None
    cv = spatial_cv(inputs, node_x, adj, truth)
    cv.pop("_res")
    metrics_path.write_text(json.dumps(cv, indent=2))
    _done(t0)
    return cv


# ------------------------------------------------------------------------------ modelos finais
def train_and_score(inputs: ModelInputs, node_x, adj, champion: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treina os modelos finais em todo o histórico e devolve (scores, contribuições por grupo)."""
    train, score_set = inputs.train, inputs.score_set
    model_gbdt = gbdt.fit(train, features=inputs.store.features)
    p_gbdt = gbdt.predict(model_gbdt, score_set)
    p_gnn = None
    if node_x is not None:
        folds = evaluate.spatial_folds(inputs.blocks)
        t, h, s = (train[c].to_numpy() for c in ("mes_estado", "hex_idx", "setor_idx"))
        model_gnn = gnn.fit(node_x, adj, t, h, s, inputs.y, val_mask=folds == 0)
        last = model_gnn.scores(node_x, adj)[-1]
        p_gnn = last[score_set["hex_idx"].to_numpy(), score_set["setor_idx"].to_numpy()]
        print(f"   correlação GBDT×GNN: {np.corrcoef(p_gbdt, p_gnn)[0, 1]:.3f}")
    scores = scoring.build_scores(score_set, p_gbdt, p_gnn, champion)
    contrib = scoring.group_contributions(model_gbdt, score_set, scores["elegivel"].to_numpy())
    return scores, contrib


def census_facts(inputs: ModelInputs) -> dict | None:
    """Fatos do Censo no entorno de cada hexágono, para o painel de detalhe do app."""
    if inputs.perfil is None:
        return None
    censo = features.perfil_entorno(inputs.perfil, inputs.panel.cells, inputs.panel.a1)
    return {c: [_r(v, 2 if c == "moradores_por_domicilio" else 1) for v in censo[c]]
            for c in ("pct_60_mais", "pct_0_14", "pct_apartamento", "moradores_por_domicilio")}


def extracts_stale(P: dict) -> bool:
    """Os extratos precisam ser refeitos: falta algum ou o lakehouse rodou depois deles."""
    if any(not (P["ml"] / name).exists() for name in EXTRATOS_OBRIGATORIOS):
        return True
    return (P["lake"] / "_relatorio.json").stat().st_mtime > (P["ml"] / "painel.parquet").stat().st_mtime


def run(source: str = "sintetico", skip_cv: bool = False, skip_lake: bool = False,
        serving_dir: Path | str | None = None, use_gnn: bool | None = None) -> None:
    if PROFILE.key != "demo":
        source = "real"
    P = paths(source)
    serving_dir = Path(serving_dir or (config.SERVING_DIR if source == "real" else config.SERVING_DIR_SINTETICO))
    serving_dir.mkdir(parents=True, exist_ok=True)
    print(f"Perfil: {PROFILE.key} · {PROFILE.label} · setores: {', '.join(config.SECTOR_KEYS)}")

    if skip_lake:
        if not (P["lake"] / "_relatorio.json").exists():
            raise SystemExit("--skip-lake exige uma execução anterior completa.")
        print("\n━━ 1-2. Landing e lakehouse: reaproveitando a execução anterior")
        if extracts_stale(P):
            print("   extratos ausentes ou mais antigos que o lakehouse: atualizando")
            extract_tables(P)
    else:
        t0 = _step(f"1. Landing ({source})")
        stage_landing(source, P)
        _done(t0)
        t0 = _step("2. Lakehouse local (Spark + Delta Lake)")
        stage_lakehouse(P)
        _done(t0)
    report = json.loads((P["lake"] / "_relatorio.json").read_text())

    t0 = _step("3. Modelos: features point-in-time a partir da gold")
    inputs = load_inputs(P)
    store, train = inputs.store, inputs.train
    train.to_parquet(P["ml"] / "treino.parquet", index=False)
    _done(t0, f"({len(inputs.ctx):,} hexágonos, {len(train):,} linhas de treino, {len(store.features) - 1} features)")
    if store.unavailable:
        print(f"   sem fonte neste landing, fora do modelo: {', '.join(store.unavailable)}")
    if len(train) < MIN_TRAIN_ROWS:
        raise SystemExit(f"Só {len(train)} linhas de treino: o landing parece ser uma amostra. "
                         "Use o landing completo para treinar.")

    node_x, adj = graph_inputs(inputs, PROFILE.use_gnn if use_gnn is None else use_gnn)
    cv = evaluate_or_reuse(inputs, node_x, adj, P, source, skip_cv)
    print_cv(cv)
    champion = scoring.pick_champion(cv)
    print(f"   campeão: {champion}")

    t0 = _step("Treinando modelos finais e escorando")
    scores, contrib = train_and_score(inputs, node_x, adj, champion)
    scores.to_parquet(P["ml"] / "scores.parquet", index=False)
    _done(t0)

    t0 = _step(f"4. Serving: exportando artefatos para {serving_dir}")
    study_path = P["ml"] / "validacao.json"
    study = json.loads(study_path.read_text()) if study_path.exists() else None
    export_serving(inputs.ctx, store, scores, contrib, cv, champion, report, serving_dir, census_facts(inputs),
                   study)
    _done(t0)


# ------------------------------------------------------------------------------ artefatos do app
def quality_summary(report: dict) -> list[dict]:
    """Números do lakehouse que a interface mostra na folha de metodologia."""
    sv = report["silver"]
    geo = sv["geocodificacao"]
    total = sum(geo.values()) or 1

    def pct(k: str) -> str:
        return f"{100 * geo.get(k, 0) / total:.1f}%".replace(".", ",")

    out = [{"label": "Retratos mensais carregados", "valor": ", ".join(report["referencias"])}]
    labels = {s.key: s.label for s in config.SECTORS}
    por_setor = sv.get("por_setor") or {}        # relatórios de execuções antigas não trazem esta contagem
    if 0 < len(por_setor) <= 3:
        out += [{"label": f"Estabelecimentos: {labels.get(k, k)}", "valor": _fmt(v)}
                for k, v in sorted(por_setor.items())]
    else:
        out.append({"label": "Estabelecimentos dos setores do estudo", "valor": _fmt(total)})
    out += [{"label": "Geocodificados pelo endereço exato", "valor": pct("exato")},
            {"label": "Geocodificados pelo centroide do CEP", "valor": pct("centroide_cep")}]
    if "centroide_cep5" in geo:
        out.append({"label": "Geocodificados pelo prefixo do CEP (5 dígitos)", "valor": pct("centroide_cep5")})
    out += [{"label": "Sem geocodificação (descartados)", "valor": pct("nao_geocodificado")},
            {"label": "População alocada nos hexágonos", "valor": _fmt(sv["populacao"])}]
    versions = sum(s["alterados"] for s in sv["scd2"])
    if len(report["referencias"]) > 1 and sv["scd2"]:
        out.append({"label": "Mudanças de situação ou endereço entre retratos (SCD2)", "valor": _fmt(versions)})
    for r in report["qualidade"]:
        if r["violacoes"] and r["regra"] != "geocodificado":
            out.append({"label": f"Regra {r['regra']} ({r['acao']})", "valor": _fmt(r["violacoes"])})
    return out


def grid_geojson(cells: list[str]) -> dict:
    """Geometria da grade; o `id` de cada feição é a posição nos vetores de score."""
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature", "id": i,
        "geometry": {"type": "Polygon", "coordinates": [grid.hex_polygon(c)]},
        "properties": {"i": i, "h3": c},
    } for i, c in enumerate(cells)]}


def hex_records(ctx: pd.DataFrame, store: features.FeatureStore, extra_hex: dict | None = None) -> list[dict]:
    """Contexto estático de cada hexágono, na ordem da grade. Campo sem fonte no landing vem nulo."""
    st = store.panel.static

    def value(col: str, i: int, cast=int):
        return cast(st[col].iat[i]) if col in store.features else None

    hexes = [{
        "h3": c, "regiao": ctx["regiao"].iat[i], "local": ctx["regiao_desc"].iat[i],
        "lat": round(float(ctx["lat"].iat[i]), 5), "lon": round(float(ctx["lon"].iat[i]), 5),
        "populacao": int(st["populacao"].iat[i]), "pop_r1": int(st["pop_r1"].iat[i]),
        "renda_r1": value("renda_r1", i),
        "publico_alvo_pct": value("publico_alvo_pct", i, _r),
        "empregos_r1": value("empregos_r1", i),
        "nao_residenciais_r1": value("nao_residenciais_r1", i),
        "dist_estacao_km": value("dist_estacao_km", i, lambda v: round(float(v), 2)),
    } for i, c in enumerate(store.panel.cells)]
    for key, values in (extra_hex or {}).items():      # perfil censitário do entorno
        for hx, v in zip(hexes, values):
            hx[key] = v
    return hexes


def sector_payloads(store: features.FeatureStore, scores: pd.DataFrame, contrib: pd.DataFrame,
                    cv: dict) -> tuple[dict, dict, list[dict], list[str]]:
    """Por setor: vetores de score, detalhe de cada hexágono e resumo. Devolve também os rótulos da série."""
    n = len(store.panel.cells)
    labels, series = scoring.competitor_series(store)
    group_keys = list(features.active_groups(store.features))
    by_sector, details, sector_meta = {}, {}, []
    for k, sector in enumerate(config.SECTORS):
        sc = scores[scores["setor"] == sector.key].sort_values("hex_idx")
        if len(sc) != n:
            raise ValueError(f"Scores de {sector.key} não cobrem a grade: {len(sc)} linhas para {n} hexágonos.")
        ct = contrib.loc[sc.index]
        el = sc["elegivel"].to_numpy()
        by_sector[sector.key] = {
            "oportunidade": [_r(v) for v in sc["oportunidade"]],
            "sobrevivencia": [_r(p * 100) if e else None for p, e in zip(sc["p"], el)],
            "saturacao": [_r(v) if e else None for v, e in zip(sc["saturacao_r1"], el)],
            "concorrentes": [int(v) for v in sc["conc_r1"]],
            "posicao": [None if np.isnan(v) else int(v) for v in sc["posicao"]],
        }
        details[sector.key] = [{
            "p_gbdt": _r(row["p_gbdt"] * 100), "p_gnn": _r(row["p_gnn"] * 100),
            "conc_r0": int(row["conc_r0"]), "conc_r2": int(row["conc_r2"]),
            "aberturas_24m": int(row["aberturas_24m_r1"]),
            "rotatividade": _r(row["rotatividade_24m_r2"] * 100),
            "fatores": [_r(v, 2) for v in ct.loc[idx, group_keys]],
            "serie": [int(v) for v in series[:, row["hex_idx"], k]],
        } for idx, row in zip(sc.index, sc.to_dict("records"))]
        sector_meta.append({
            "key": sector.key, "label": sector.label, "cnae": sector.cnae, "cnae_desc": sector.cnae_desc,
            "historico": (cv.get("por_setor") or {}).get(sector.key),
            "elegiveis": int(el.sum()),
            "sobrevivencia_media": _r(sc.loc[el, "p"].mean() * 100),
            "saturacao_mediana": _r(sc.loc[el, "saturacao_r1"].median()),
            "ativos": int(store.panel.ativos[-1, :, k].sum()),
        })
    return by_sector, details, sector_meta, labels


def model_summary(cv: dict, champion: str, study: dict | None = None) -> dict:
    """Bloco `modelo` do meta.json: métricas da validação espacial e, se houver, o resumo do estudo."""
    def scalars(name: str) -> dict | None:
        return {k: round(v, 4) for k, v in cv[name].items() if not isinstance(v, list)} if name in cv else None

    gnn_folds = cv["gnn"]["auc_por_fold"] if "gnn" in cv else None
    gbdt_folds = cv["gbdt"]["auc_por_fold"]
    return {
        "campeao": champion,
        "margem_desafiante": scoring.CHALLENGER_MARGIN,
        "n_treino": cv["n_treino"], "taxa_sobrevivencia": _r(cv["taxa_sobrevivencia"] * 100),
        "gbdt": scalars("gbdt"), "gnn": scalars("gnn"), "setor": scalars("setor"),
        "gbdt_auc_por_fold": [round(v, 4) for v in gbdt_folds],
        "gnn_auc_por_fold": [round(v, 4) for v in gnn_folds] if gnn_folds else None,
        "folds_vencidos_pela_gnn": int(sum(g > b for g, b in zip(gnn_folds, gbdt_folds))) if gnn_folds else None,
        "por_setor": cv.get("por_setor"),
        "gbdt_cv_aleatoria_auc": round(cv["gbdt_cv_aleatoria_auc"], 4),
        "teto_auc": None if cv.get("teto_auc") is None else round(cv["teto_auc"], 4),
        "validacao": None if study is None else {k: round(v, 4) if isinstance(v, float) else v
                                                 for k, v in (study.get("resumo_app") or {}).items()} or None,
    }


def export_serving(ctx: pd.DataFrame, store: features.FeatureStore, scores: pd.DataFrame, contrib: pd.DataFrame,
                   cv: dict, champion: str, report: dict, out: Path = config.SERVING_DIR,
                   extra_hex: dict | None = None, study: dict | None = None) -> None:
    """Grava o contrato de arquivos do app: grid.geojson, hexes.json, scores.json, details.json e meta.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cells = store.panel.cells
    st = store.panel.static
    (out / "grid.geojson").write_text(json.dumps(grid_geojson(cells), separators=(",", ":")))
    hexes = hex_records(ctx, store, extra_hex)
    (out / "hexes.json").write_text(json.dumps(hexes, ensure_ascii=False, separators=(",", ":")))
    by_sector, details, sector_meta, labels = sector_payloads(store, scores, contrib, cv)
    (out / "scores.json").write_text(json.dumps(by_sector, separators=(",", ":")))
    (out / "details.json").write_text(json.dumps(details, separators=(",", ":")))

    groups = features.active_groups(store.features)
    last = config.index_to_month(store.panel.n_months - 1)
    eligible_any = scores.groupby("hex_idx")["elegivel"].any()
    modo = report["modo"]

    def median(col: str) -> int | None:
        return int(np.median(st.loc[eligible_any.to_numpy(), col])) if col in store.features else None

    com_fonte = {g["label"] for g in groups.values()}
    ausentes = sorted({features.FEATURE_GROUPS[k]["label"] for k in features.SOURCE_GROUPS} - com_fonte)
    so_municipio = report.get("contexto_municipio") and not report.get("contexto_extra")
    meta = {
        "produto": PROFILE.produto,
        "perfil": PROFILE.key,
        "renda_nivel": "municipio" if so_municipio else "hexagono",
        "cidade": config.CITY,
        "dados": {
            "modo": modo,
            "aviso": AVISOS[modo] + (AVISO_RENDA["renda_pc" in store.features] if modo == "real" else ""),
            "referencia": last,
            "referencia_label": f"{MONTHS_PT[int(last[5:]) - 1]} de {last[:4]}",
            "qualidade": quality_summary(report),
            "fontes_ausentes": ausentes,
        },
        "grade": {"h3_res": config.H3_RES, "hexagonos": len(cells), "elegiveis": int(eligible_any.sum())},
        "setores": sector_meta,
        "serie_labels": labels,
        "fatores": [{"key": k, "label": g["label"]} for k, g in groups.items()],
        "regras": {
            "min_pop_r1": config.MIN_POP_R1, "min_empregos_r1": config.MIN_JOBS_R1,
            "peso_sobrevivencia": config.OPP_WEIGHT_SURVIVAL, "peso_espaco_em_branco": config.OPP_WEIGHT_WHITESPACE,
            "horizonte_meses": config.HORIZON_MONTHS,
        },
        "modelo": model_summary(cv, champion, study),
        "medianas": {"renda_r1": median("renda_r1"), "pop_r1": median("pop_r1"),
                     "empregos_r1": median("empregos_r1")},
        "gerado_em": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["sintetico", "real"], default="sintetico")
    ap.add_argument("--skip-cv", action="store_true", help="reaproveita as métricas de validação já salvas")
    ap.add_argument("--skip-lake", action="store_true", help="reaproveita landing e lakehouse da execução anterior")
    ap.add_argument("--serving-dir", default=None,
                    help="onde gravar os artefatos do app (padrão: app/data com dado real, "
                         "app/data_sintetico com o sintético)")
    a = ap.parse_args(argv)
    run(a.source, a.skip_cv, a.skip_lake, a.serving_dir)


if __name__ == "__main__":
    main()
