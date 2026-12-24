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
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config, features, grid, scoring, synth
from .models import evaluate, gbdt, gnn

PROFILE = config.PROFILE
MONTHS_PT = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
             "setembro", "outubro", "novembro", "dezembro"]
AVISOS = {
    "sintetico": "Nenhum estabelecimento, endereço ou indicador exibido é real; apenas o contorno do "
                 "município vem do IBGE.",
    "real": "Estabelecimentos da base aberta de CNPJ da Receita Federal; endereços e população do IBGE "
            "(CNEFE e Censo 2022). O Censo 2022 não publica rendimento por setor censitário: ",
}
AVISO_RENDA = {True: "a renda exibida é a do município.", False: "este recorte não usa renda."}


def paths(source: str) -> dict:
    tag = source if PROFILE.key == "demo" else PROFILE.key
    return {"landing": config.DATA_DIR / f"landing_{tag}", "lake": config.DATA_DIR / f"lake_{tag}",
            "ml": config.DATA_DIR / f"ml_{tag}"}


def _step(msg: str) -> float:
    print(f"\n━━ {msg}", flush=True)
    return time.time()


def _done(t0: float, extra: str = "") -> None:
    print(f"   ok em {time.time() - t0:.1f}s {extra}", flush=True)


def _r(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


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
    from .lakehouse import run as lake_run          # importa o Spark só quando esta etapa roda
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
        P["ml"].mkdir(parents=True, exist_ok=True)
        (lake.read("gold", "hex_setor_mes").select("h3", "setor", "mes", "aberturas", "baixas", "conc_r0")
         .toPandas().to_parquet(P["ml"] / "painel.parquet", index=False))
        lake.read("gold", "treino").select("cnpj", "h3", "setor", "mes_estado", "sobreviveu_24m") \
            .toPandas().to_parquet(P["ml"] / "treino_base.parquet", index=False)
        lake.read("silver", "hex_contexto").toPandas().to_parquet(P["ml"] / "contexto.parquet", index=False)
        if lake.exists("bronze", "contexto_municipio"):
            lake.read("bronze", "contexto_municipio").toPandas().to_parquet(P["ml"] / "municipios.parquet", index=False)
        if lake.exists("silver", "hex_perfil"):
            lake.read("silver", "hex_perfil").toPandas().to_parquet(P["ml"] / "perfil.parquet", index=False)
    finally:
        if own:
            spark.stop()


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
        print(f"   {len(orphans)} hexágonos com estabelecimento e sem endereço cadastrado: contexto herdado do vizinho")
    ctx = ctx.sort_values("h3").reset_index(drop=True)
    latlng = np.array([h3.cell_to_latlng(c) for c in ctx["h3"]])
    ctx["lat"], ctx["lon"] = latlng[:, 0], latlng[:, 1]
    mun = load_municipios(P)
    nomes = dict(zip(mun["cod_municipio"], mun["nome"])) if mun is not None else {}
    ctx["regiao"] = ctx["cod_municipio"].map(nomes).fillna("Município " + ctx["cod_municipio"].astype(str))
    # Posição relativa ao centro de massa da população do município.
    w = ctx["populacao"].clip(lower=1)
    c_lat = (ctx["lat"] * w).groupby(ctx["cod_municipio"]).transform("sum") / w.groupby(ctx["cod_municipio"]).transform("sum")
    c_lon = (ctx["lon"] * w).groupby(ctx["cod_municipio"]).transform("sum") / w.groupby(ctx["cod_municipio"]).transform("sum")
    dist = grid.haversine_km(ctx["lat"], ctx["lon"], c_lat, c_lon)
    bearing = np.degrees(np.arctan2((ctx["lon"] - c_lon) * np.cos(np.radians(ctx["lat"])), ctx["lat"] - c_lat)) % 360
    direction = np.array(synth.DIRECTIONS)[(((bearing + 22.5) % 360) // 45).astype(int)]
    km = dist.map(lambda d: f"{d:.1f}".replace(".", ","))
    ctx["regiao_desc"] = np.where(dist < 1.0, ctx["regiao"] + " · região central",
                                  ctx["regiao"] + " · " + km + " km a " + direction + " do centro")
    return ctx


def run(source: str = "sintetico", skip_cv: bool = False, skip_lake: bool = False,
        serving_dir: Path | None = None) -> None:
    if PROFILE.key != "demo":
        source = "real"
    P = paths(source)
    serving_dir = Path(serving_dir or (config.SERVING_DIR if source == "real" else config.SERVING_DIR_SINTETICO))
    serving_dir.mkdir(parents=True, exist_ok=True)
    print(f"Perfil: {PROFILE.key} · {PROFILE.label} · setores: {', '.join(config.SECTOR_KEYS)}")

    if skip_lake:
        if not (P["ml"] / "painel.parquet").exists():
            raise SystemExit("--skip-lake exige uma execução anterior completa.")
        print("\n━━ 1-2. Landing e lakehouse: reaproveitando a execução anterior")
        stamp = P["ml"] / "painel.parquet"
        if (P["lake"] / "_relatorio.json").stat().st_mtime > stamp.stat().st_mtime:
            print("   o lakehouse é mais novo que os extratos: atualizando os extratos")
            extract_tables(P)
    else:
        t0 = _step(f"1. Landing ({source})")
        stage_landing(source, P)
        _done(t0)
        t0 = _step("2. Lakehouse local (Spark + Delta Lake)")
        stage_lakehouse(P)
        _done(t0)
    report = json.loads((P["lake"] / "_relatorio.json").read_text())

    # ---- features -------------------------------------------------------
    t0 = _step("3. Modelos: features point-in-time a partir da gold")
    ctx = hex_context(P)
    perfil = pd.read_parquet(P["ml"] / "perfil.parquet") if (P["ml"] / "perfil.parquet").exists() else None
    panel = features.panel_from_gold(pd.read_parquet(P["ml"] / "painel.parquet"), ctx, perfil)
    store = features.FeatureStore(panel)
    train = features.training_set_from_gold(pd.read_parquet(P["ml"] / "treino_base.parquet"), store)
    score_set = features.build_scoring_set(store)
    train.to_parquet(P["ml"] / "treino.parquet", index=False)
    _done(t0, f"({len(ctx):,} hexágonos, {len(train):,} linhas de treino, {len(store.features) - 1} features)")
    if store.unavailable:
        print(f"   sem fonte neste landing, fora do modelo: {', '.join(store.unavailable)}")
    if len(train) < 2000:
        raise SystemExit(f"Só {len(train)} linhas de treino: o landing parece ser uma amostra. "
                         "Use o landing completo para treinar.")

    use_gnn = PROFILE.use_gnn
    node_x = features.node_features(store)[0] if use_gnn else None
    adj = gnn.mean_adjacency(grid.edge_index(panel.cells), len(panel.cells)) if use_gnn else None
    blocks = train["hex_idx"].map(ctx["bloco"])
    y = train["sobreviveu_24m"].to_numpy()

    # ---- avaliação ------------------------------------------------------
    metrics_path = P["ml"] / "metricas.json"
    if skip_cv and metrics_path.exists():
        cv = json.loads(metrics_path.read_text())
        print("\n━━ Validação cruzada: reaproveitando métricas salvas")
    else:
        t0 = _step("Validação cruzada espacial (5 folds de blocos H3)")
        res = evaluate.cross_validate(train, blocks, node_x, adj)
        cv = {k: res[k] for k in ("gbdt", "gnn", "setor") if k in res}
        cv["gbdt_cv_aleatoria_auc"] = evaluate.random_cv_auc(train)
        cv["teto_auc"] = None
        if (P["ml"] / "verdade.parquet").exists() and source == "sintetico":
            # Só existe porque o dado é simulado: AUC de quem conhece a probabilidade real do local.
            truth = train[["cnpj"]].merge(pd.read_parquet(P["ml"] / "verdade.parquet"), on="cnpj", how="left")
            cv["teto_auc"] = evaluate.metrics(y, truth["p_local_real"].to_numpy(), res["folds"])["auc"]
        # Desempenho dentro de cada setor: a média geral esconde setores em que o modelo vai pior.
        cv["por_setor"] = {}
        for key, idx in zip(config.SECTOR_KEYS, range(config.N_SECTORS)):
            m = (train["setor_idx"] == idx).to_numpy()
            ok = m.sum() >= 50 and 0 < y[m].mean() < 1
            cv["por_setor"][key] = {"n": int(m.sum()), "taxa_sobrevivencia": float(y[m].mean()) if m.any() else None,
                                    "auc_gbdt": float(roc_auc_score(y[m], res["oof"]["gbdt"][m])) if ok else None}
        cv["n_treino"] = int(len(train))
        cv["taxa_sobrevivencia"] = float(y.mean())
        metrics_path.write_text(json.dumps(cv, indent=2))
        _done(t0)
    teto = "n/d" if cv.get("teto_auc") is None else f"{cv['teto_auc']:.4f}"
    gnn_txt = f" | GNN {cv['gnn']['auc']:.4f}" if "gnn" in cv else " | GNN não treinada nesta escala"
    print(f"   AUC espacial  GBDT {cv['gbdt']['auc']:.4f}{gnn_txt} | só setor {cv['setor']['auc']:.4f} | teto {teto}")
    print(f"   AUC do GBDT com folds aleatórios: {cv['gbdt_cv_aleatoria_auc']:.4f}")
    for key, v in cv.get("por_setor", {}).items():
        auc = "n/d" if v["auc_gbdt"] is None else f"{v['auc_gbdt']:.4f}"
        taxa = "n/d" if v["taxa_sobrevivencia"] is None else f"{v['taxa_sobrevivencia']:.1%}"
        print(f"   {key}: {v['n']:,} aberturas, {taxa} sobrevivem 24 meses, AUC {auc}")
    champion = scoring.pick_champion(cv)
    print(f"   campeão: {champion}")

    # ---- modelos finais e escoragem --------------------------------------
    t0 = _step("Treinando modelos finais e escorando")
    model_gbdt = gbdt.fit(train)
    p_gbdt = gbdt.predict(model_gbdt, score_set)
    p_gnn = None
    if use_gnn:
        folds = evaluate.spatial_folds(blocks)
        t, h, s = (train[c].to_numpy() for c in ("mes_estado", "hex_idx", "setor_idx"))
        model_gnn = gnn.fit(node_x, adj, t, h, s, y, val_mask=folds == 0)
        p_gnn = model_gnn.scores(node_x, adj)[-1][score_set["hex_idx"].to_numpy(), score_set["setor_idx"].to_numpy()]
    scores = scoring.build_scores(score_set, p_gbdt, p_gnn, champion)
    contrib = scoring.group_contributions(model_gbdt, score_set, scores["elegivel"].to_numpy())
    scores.to_parquet(P["ml"] / "scores.parquet", index=False)
    _done(t0, "" if p_gnn is None else f"(correlação GBDT×GNN: {np.corrcoef(p_gbdt, p_gnn)[0, 1]:.3f})")

    extra_hex = None
    if perfil is not None:          # fatos do Censo no painel de detalhe do app
        censo = features.perfil_entorno(perfil, panel.cells, panel.a1)
        extra_hex = {c: [_r(v, 2 if c == "moradores_por_domicilio" else 1) for v in censo[c]]
                     for c in ("pct_60_mais", "pct_0_14", "pct_apartamento", "moradores_por_domicilio")}

    # ---- artefatos do app ------------------------------------------------
    t0 = _step(f"4. Serving: exportando artefatos para {serving_dir}")
    export_serving(ctx, store, scores, contrib, cv, champion, report, serving_dir, extra_hex)
    _done(t0)


def quality_summary(report: dict) -> list[dict]:
    """Números do lakehouse que a interface mostra na folha de metodologia."""
    sv = report["silver"]
    geo = sv["geocodificacao"]
    total = sum(geo.values()) or 1
    pct = lambda k: f"{100 * geo.get(k, 0) / total:.1f}%".replace(".", ",")   # noqa: E731
    fmt = lambda v: f"{v:,}".replace(",", ".")                                  # noqa: E731
    out = [{"label": "Retratos mensais carregados", "valor": ", ".join(report["referencias"])}]
    labels = {s.key: s.label for s in config.SECTORS}
    por_setor = sv.get("por_setor") or {}        # relatórios de execuções antigas não trazem esta contagem
    if 0 < len(por_setor) <= 3:
        out += [{"label": f"Estabelecimentos: {labels.get(k, k)}", "valor": fmt(v)} for k, v in sorted(por_setor.items())]
    else:
        out.append({"label": "Estabelecimentos dos setores do estudo", "valor": fmt(total)})
    out += [{"label": "Geocodificados pelo endereço exato", "valor": pct("exato")},
            {"label": "Geocodificados pelo centroide do CEP", "valor": pct("centroide_cep")}]
    if "centroide_cep5" in geo:
        out.append({"label": "Geocodificados pelo prefixo do CEP (5 dígitos)", "valor": pct("centroide_cep5")})
    out += [{"label": "Sem geocodificação (descartados)", "valor": pct("nao_geocodificado")},
            {"label": "População alocada nos hexágonos", "valor": fmt(sv["populacao"])}]
    versions = sum(s["alterados"] for s in sv["scd2"])
    if len(report["referencias"]) > 1 and sv["scd2"]:
        out.append({"label": "Mudanças de situação ou endereço entre retratos (SCD2)", "valor": fmt(versions)})
    for r in report["qualidade"]:
        if r["violacoes"] and r["regra"] != "geocodificado":
            out.append({"label": f"Regra {r['regra']} ({r['acao']})", "valor": fmt(r["violacoes"])})
    return out


def export_serving(ctx, store, scores, contrib, cv, champion, report, out: Path = config.SERVING_DIR,
                   extra_hex: dict | None = None) -> None:
    """Grava o contrato de arquivos do app."""
    cells = store.panel.cells
    n = len(cells)
    st = store.panel.static

    geo = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "id": i,
        "geometry": {"type": "Polygon", "coordinates": [grid.hex_polygon(c)]},
        "properties": {"i": i, "h3": c},
    } for i, c in enumerate(cells)]}
    (out / "grid.geojson").write_text(json.dumps(geo, separators=(",", ":")))

    has = lambda col: col in store.features          # noqa: E731  (fonte disponível neste landing)
    hexes = [{
        "h3": c, "regiao": ctx["regiao"].iat[i], "local": ctx["regiao_desc"].iat[i],
        "lat": round(float(ctx["lat"].iat[i]), 5), "lon": round(float(ctx["lon"].iat[i]), 5),
        "populacao": int(st["populacao"].iat[i]), "pop_r1": int(st["pop_r1"].iat[i]),
        "renda_r1": int(st["renda_r1"].iat[i]) if has("renda_r1") else None,
        "publico_alvo_pct": _r(st["publico_alvo_pct"].iat[i]) if has("publico_alvo_pct") else None,
        "empregos_r1": int(st["empregos_r1"].iat[i]) if has("empregos_r1") else None,
        "nao_residenciais_r1": int(st["nao_residenciais_r1"].iat[i]) if has("nao_residenciais_r1") else None,
        "dist_estacao_km": round(float(st["dist_estacao_km"].iat[i]), 2) if has("dist_estacao_km") else None,
    } for i, c in enumerate(cells)]
    for key, values in (extra_hex or {}).items():      # perfil censitário do entorno
        for h, v in zip(hexes, values):
            h[key] = v
    (out / "hexes.json").write_text(json.dumps(hexes, ensure_ascii=False, separators=(",", ":")))

    labels, series = scoring.competitor_series(store)
    groups = features.active_groups(store.features)
    group_keys = list(groups)
    by_sector, details, sector_meta = {}, {}, []
    for k, sector in enumerate(config.SECTORS):
        sc = scores[scores["setor"] == sector.key].sort_values("hex_idx")
        assert len(sc) == n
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
            "p_gbdt": _r(row.p_gbdt * 100), "p_gnn": _r(row.p_gnn * 100),
            "conc_r0": int(row.conc_r0), "conc_r2": int(row.conc_r2),
            "aberturas_24m": int(row.aberturas_24m_r1),
            "rotatividade": _r(row.rotatividade_24m_r2 * 100),
            "fatores": [_r(v, 2) for v in ct.loc[idx, group_keys]],
            "serie": [int(v) for v in series[:, row.hex_idx, k]],
        } for idx, row in zip(sc.index, sc.itertuples())]
        sector_meta.append({
            "key": sector.key, "label": sector.label, "cnae": sector.cnae, "cnae_desc": sector.cnae_desc,
            "historico": (cv.get("por_setor") or {}).get(sector.key),
            "elegiveis": int(el.sum()),
            "sobrevivencia_media": _r(sc.loc[el, "p"].mean() * 100),
            "saturacao_mediana": _r(sc.loc[el, "saturacao_r1"].median()),
            "ativos": int(store.panel.ativos[-1, :, k].sum()),
        })
    (out / "scores.json").write_text(json.dumps(by_sector, separators=(",", ":")))
    (out / "details.json").write_text(json.dumps(details, separators=(",", ":")))

    last = config.index_to_month(store.panel.n_months - 1)
    eligible_any = scores.groupby("hex_idx")["elegivel"].any()
    modo = report["modo"]
    med = lambda col: int(np.median(st.loc[eligible_any.to_numpy(), col])) if has(col) else None   # noqa: E731
    meta = {
        "produto": PROFILE.produto,
        "perfil": PROFILE.key,
        "renda_nivel": "municipio" if report.get("contexto_municipio") and not report.get("contexto_extra") else "hexagono",
        "cidade": config.CITY,
        "dados": {
            "modo": modo,
            "aviso": AVISOS[modo] + (AVISO_RENDA["renda_pc" in store.features] if modo == "real" else ""),
            "referencia": last,
            "referencia_label": f"{MONTHS_PT[int(last[5:]) - 1]} de {last[:4]}",
            "qualidade": quality_summary(report),
            "fontes_ausentes": sorted({g["label"] for g in features.FEATURE_GROUPS.values()} - {g["label"] for g in groups.values()}),
        },
        "grade": {"h3_res": config.H3_RES, "hexagonos": n, "elegiveis": int(eligible_any.sum())},
        "setores": sector_meta,
        "serie_labels": labels,
        "fatores": [{"key": k, "label": g["label"]} for k, g in groups.items()],
        "regras": {
            "min_pop_r1": config.MIN_POP_R1, "min_empregos_r1": config.MIN_JOBS_R1,
            "peso_sobrevivencia": config.OPP_WEIGHT_SURVIVAL, "peso_espaco_em_branco": config.OPP_WEIGHT_WHITESPACE,
            "horizonte_meses": config.HORIZON_MONTHS,
        },
        "modelo": {
            "campeao": champion,
            "margem_desafiante": scoring.CHALLENGER_MARGIN,
            "n_treino": cv["n_treino"], "taxa_sobrevivencia": _r(cv["taxa_sobrevivencia"] * 100),
            "gbdt": {k: round(v, 4) for k, v in cv["gbdt"].items() if not isinstance(v, list)},
            "gnn": {k: round(v, 4) for k, v in cv["gnn"].items() if not isinstance(v, list)} if "gnn" in cv else None,
            "setor": {k: round(v, 4) for k, v in cv["setor"].items() if not isinstance(v, list)},
            "gbdt_auc_por_fold": [round(v, 4) for v in cv["gbdt"]["auc_por_fold"]],
            "gnn_auc_por_fold": [round(v, 4) for v in cv["gnn"]["auc_por_fold"]] if "gnn" in cv else None,
            "folds_vencidos_pela_gnn": (int(sum(g > b for g, b in zip(cv["gnn"]["auc_por_fold"], cv["gbdt"]["auc_por_fold"])))
                                        if "gnn" in cv else None),
            "por_setor": cv.get("por_setor"),
            "gbdt_cv_aleatoria_auc": round(cv["gbdt_cv_aleatoria_auc"], 4),
            "teto_auc": None if cv.get("teto_auc") is None else round(cv["teto_auc"], 4),
        },
        "medianas": {"renda_r1": med("renda_r1"), "pop_r1": med("pop_r1"), "empregos_r1": med("empregos_r1")},
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["sintetico", "real"], default="sintetico")
    ap.add_argument("--skip-cv", action="store_true", help="reaproveita as métricas de validação já salvas")
    ap.add_argument("--skip-lake", action="store_true", help="reaproveita landing e lakehouse da execução anterior")
    ap.add_argument("--serving-dir", default=None,
                    help="onde gravar os artefatos do app (padrão: app/data com dado real, app/data_sintetico com o sintético)")
    a = ap.parse_args()
    run(a.source, a.skip_cv, a.skip_lake, a.serving_dir)
