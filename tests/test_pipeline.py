"""Orquestração e exportação, sem Spark: os extratos do lakehouse são fabricados aqui em Parquet.

Cobre o que fica entre a gold e o app: montar as entradas dos modelos, validar, treinar, escorar,
gravar o contrato de arquivos do app e rodar o estudo de validação. A cidade de teste tem 6 mil
estabelecimentos aleatórios; os números não significam nada, o que se confere é o encaixe.
"""
import json

import numpy as np
import pandas as pd
import pytest

from geoscore import config, estudo, features, grid, pipeline, relatorio, scoring
from geoscore.models import evaluate, gbdt

AS_OF = "2026-12-01"
N_MONTHS = config.month_to_index(AS_OF[:7])
SEGMENTO_DO_SETOR = {"farmacia": "varejo_outros", "restaurante": "alimentacao", "cafe_lanchonete": "alimentacao",
                     "academia": "lazer_esporte", "pet_shop": "varejo_outros", "minimercado": "varejo_alimentar"}


def _estabelecimentos(cells, n=6000, seed=7):
    rng = np.random.default_rng(seed)
    inicio = pd.Timestamp("2008-01-01") + pd.to_timedelta(rng.integers(0, 6200, n), unit="D")
    codigo = rng.choice([2, 8, 4], n, p=[0.6, 0.3, 0.1])
    vida = pd.to_timedelta(rng.integers(30, 2500, n), unit="D")
    fim = (inicio + vida).where(inicio + vida < pd.Timestamp("2026-11-01"), pd.Timestamp("2026-10-15"))
    return pd.DataFrame({
        "cnpj": [f"{i:014d}" for i in range(n)],
        "h3": rng.choice(cells[200:1800:8], n),          # 200 hexágonos espalhados por vários blocos
        "setor": rng.choice(config.SECTOR_KEYS, n),
        "data_inicio_atividade": inicio,
        "situacao_codigo": codigo,
        "situacao_cadastral": pd.Series(codigo).map({2: "ATIVA", 8: "BAIXADA", 4: "INAPTA"}),
        "data_situacao_cadastral": np.where(codigo == 2, inicio, fim),
        "encerrada": codigo != 2,
        "geocode_qualidade": "exato",
    })


def _painel_longo(panel):
    """O painel em formato de tabela gold: uma linha por (hexágono com movimento, setor, mês)."""
    vivos = np.flatnonzero(panel.cum_aberturas[-1].sum(axis=1) > 0)
    meses = pd.date_range(config.HISTORY_START + "-01", periods=panel.n_months, freq="MS")
    aberturas = np.diff(panel.cum_aberturas, axis=0, prepend=0)
    baixas = np.diff(panel.cum_baixas, axis=0, prepend=0)
    m, h, s = np.meshgrid(np.arange(panel.n_months), vivos, np.arange(config.N_SECTORS), indexing="ij")
    m, h, s = m.ravel(), h.ravel(), s.ravel()
    return pd.DataFrame({"h3": np.array(panel.cells)[h], "setor": np.array(config.SECTOR_KEYS)[s], "mes": meses[m],
                         "aberturas": aberturas[m, h, s], "baixas": baixas[m, h, s],
                         "conc_r0": panel.ativos[m, h, s]})


def _segmentos(est):
    """Eventos do comércio geral a partir dos mesmos estabelecimentos, como a gold esparsa os traria."""
    mes = lambda d: d.dt.to_period("M").dt.to_timestamp()     # noqa: E731
    nasc = features._month_idx(est["data_inicio_atividade"])
    vida = (est["data_situacao_cadastral"] - est["data_inicio_atividade"]).dt.days
    base = pd.DataFrame({"h3": est["h3"], "segmento": est["setor"].map(SEGMENTO_DO_SETOR), "nasc": nasc})
    ab = base.assign(mes=mes(est["data_inicio_atividade"]), aberturas=1, baixas=0, nascimento_aberturas=nasc,
                     nascimento_baixas=0, aberturas_falharam_24m=(est["encerrada"] & (vida < 730)).astype(int))
    bx = base[est["encerrada"]].assign(mes=mes(est.loc[est["encerrada"], "data_situacao_cadastral"]), aberturas=0,
                                       baixas=1, nascimento_aberturas=0, nascimento_baixas=lambda d: d["nasc"],
                                       aberturas_falharam_24m=0)
    todos = pd.concat([ab, bx]).drop(columns="nasc")
    return todos.groupby(["h3", "segmento", "mes"], as_index=False).sum()


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Pastas landing/lake/ml de um estudo já processado pelo lakehouse, sem ter rodado o Spark."""
    root = tmp_path_factory.mktemp("geoscore")
    P = {"landing": root / "landing_x", "lake": root / "lake_x", "ml": root / "ml_x"}
    for d in P.values():
        d.mkdir()
    g = grid.build_grid()
    rng = np.random.default_rng(3)
    ctx = pd.DataFrame({"h3": g["h3"], "bloco": g["bloco"], "cod_municipio": "3550308",
                        "populacao": rng.integers(300, 9000, len(g)).astype(float),
                        "domicilios": 900, "enderecos_nao_residenciais": rng.integers(0, 300, len(g)),
                        "setores_sem_censo": 0})
    for c in ("renda_pc", "empregos", "dist_estacao_km", "publico_alvo_pct", "pib_pc", "salario_medio"):
        ctx[c] = np.nan
    est = _estabelecimentos(g["h3"].tolist())
    # Como no dado real, alguns hexágonos têm estabelecimento (pelo centro do CEP) e nenhum endereço do
    # CNEFE: ficam sem contexto no lakehouse. Contam como concorrentes, mas não viram linha de treino.
    sem_contexto = sorted(est["h3"].unique())[:3]
    ctx = ctx[~ctx["h3"].isin(sem_contexto)].reset_index(drop=True)
    ctx_grade = g[["h3", "bloco"]].merge(ctx.drop(columns=["bloco"]), on="h3", how="left")
    panel = features.build_panel(est, ctx_grade, N_MONTHS)
    treino = features.build_training_set(est[~est["h3"].isin(sem_contexto)].reset_index(drop=True),
                                         features.FeatureStore(panel), AS_OF)
    mes_estado = pd.to_datetime([config.index_to_month(int(t)) + "-01" for t in treino["mes_estado"]]).date

    report = {
        "modo": "real", "referencias": ["2026-12"], "data_de_corte": AS_OF, "contexto_extra": False,
        "contexto_municipio": False,
        "silver": {"geocodificacao": {"exato": 4500, "centroide_cep": 1500, "nao_geocodificado": 250},
                   "por_setor": est["setor"].value_counts().to_dict(), "populacao": 1234567,
                   "scd2": [{"referencia": "2026-12", "novos": 6000, "alterados": 0}], "comercio_geral": None},
        "gold": {"treino_linhas": len(treino)},
        "qualidade": [{"tabela": "silver.estabelecimentos", "regra": "geocodificado", "violacoes": 250,
                       "acao": "descarta"},
                      {"tabela": "silver.estabelecimentos_scd2", "regra": "situacao_conhecida", "violacoes": 7,
                       "acao": "descarta"},
                      {"tabela": "gold.treino", "regra": "rotulo_binario", "violacoes": 0, "acao": "avisa"}],
    }
    (P["lake"] / "_relatorio.json").write_text(json.dumps(report))     # antes dos extratos, como no fluxo real
    ctx.to_parquet(P["ml"] / "contexto.parquet", index=False)
    est.to_parquet(P["ml"] / "estabelecimentos.parquet", index=False)
    _painel_longo(panel).to_parquet(P["ml"] / "painel.parquet", index=False)
    _segmentos(est).to_parquet(P["ml"] / "segmentos.parquet", index=False)
    treino[["cnpj", "h3", "setor", "sobreviveu_24m"]].assign(mes_estado=mes_estado) \
        .to_parquet(P["ml"] / "treino_base.parquet", index=False)
    return {"P": P, "report": report, "est": est, "treino": treino, "serving": root / "serving",
            "sem_contexto": sem_contexto}


@pytest.fixture
def rapido(monkeypatch, projeto):
    """Aponta o pipeline para o projeto de teste e encurta o gradient boosting."""
    monkeypatch.setattr(pipeline, "paths", lambda source: projeto["P"])
    monkeypatch.setattr(pipeline, "MIN_TRAIN_ROWS", 500)
    monkeypatch.setitem(gbdt.PARAMS, "max_iter", 15)
    monkeypatch.setitem(gbdt.PARAMS, "early_stopping", False)
    monkeypatch.setattr(evaluate, "MIN_TEST_ROWS", 30)       # a cidade de teste tem poucas aberturas por ano
    return projeto


# ------------------------------------------------------------------ peças pequenas
def test_caminhos_por_fonte():
    P = pipeline.paths("real")
    assert {k: v.name for k, v in P.items()} == {"landing": "landing_real", "lake": "lake_real", "ml": "ml_real"}
    assert pipeline.paths("sintetico")["ml"] == config.DATA_DIR / "ml_sintetico"


def test_arredondamento_para_o_json():
    assert pipeline._r(0.123456, 2) == 0.12 and pipeline._r(np.float32(2.26)) == 2.3
    assert pipeline._r(None) is None and pipeline._r(float("nan")) is None
    assert pipeline._fmt(1234567) == "1.234.567"


def test_resumo_de_qualidade_do_lakehouse(projeto):
    linhas = {q["label"]: q["valor"] for q in pipeline.quality_summary(projeto["report"])}
    assert linhas["Retratos mensais carregados"] == "2026-12"
    assert linhas["Estabelecimentos dos setores do estudo"] == "6.250"           # soma dos níveis de geocodificação
    assert linhas["Geocodificados pelo endereço exato"] == "72,0%"
    assert linhas["Sem geocodificação (descartados)"] == "4,0%"
    assert linhas["Regra situacao_conhecida (descarta)"] == "7"
    # regra sem violação não aparece; a de geocodificação já está nas porcentagens; um retrato só não tem SCD2
    assert not any("rotulo_binario" in k or "Regra geocodificado" in k or "SCD2" in k for k in linhas)

    varios = json.loads(json.dumps(projeto["report"]))
    varios["referencias"] = ["2026-11", "2026-12"]
    varios["silver"]["scd2"].append({"referencia": "2026-12", "novos": 10, "alterados": 1165})
    varios["silver"]["por_setor"] = {"farmacia": 1200, "pet_shop": 800}
    varios["silver"]["geocodificacao"]["centroide_cep5"] = 50
    linhas = {q["label"]: q["valor"] for q in pipeline.quality_summary(varios)}
    assert linhas["Mudanças de situação ou endereço entre retratos (SCD2)"] == "1.165"
    assert linhas["Estabelecimentos: Farmácia"] == "1.200" and "Estabelecimentos dos setores do estudo" not in linhas
    assert "Geocodificados pelo prefixo do CEP (5 dígitos)" in linhas


def test_resumo_do_modelo_aceita_metricas_antigas_e_sem_rede():
    antigo = {"gbdt": {"auc": 0.61234, "brier": 0.16, "auc_por_fold": [0.6, 0.62]},
              "setor": {"auc": 0.55, "auc_por_fold": [0.54, 0.56]},
              "gbdt_cv_aleatoria_auc": 0.63, "n_treino": 1000, "taxa_sobrevivencia": 0.785}
    m = pipeline.model_summary(antigo, "gbdt")
    assert m["gbdt"] == {"auc": 0.6123, "brier": 0.16} and m["gnn"] is None and m["gnn_auc_por_fold"] is None
    assert m["folds_vencidos_pela_gnn"] is None and m["teto_auc"] is None and m["validacao"] is None
    assert m["taxa_sobrevivencia"] == 78.5 and m["margem_desafiante"] == scoring.CHALLENGER_MARGIN

    com_rede = antigo | {"gnn": {"auc": 0.62, "auc_por_fold": [0.61, 0.61]}, "teto_auc": 0.65612}
    m = pipeline.model_summary(com_rede, "gnn", {"resumo_app": {"auc_temporal": 0.6}})
    assert m["folds_vencidos_pela_gnn"] == 1 and m["teto_auc"] == 0.6561 and m["campeao"] == "gnn"
    assert m["validacao"] == {"auc_temporal": 0.6}


def test_extratos_desatualizados(projeto, tmp_path):
    assert not pipeline.extracts_stale(projeto["P"])
    vazio = {"lake": projeto["P"]["lake"], "ml": tmp_path}
    assert pipeline.extracts_stale(vazio)                    # falta extrato


# ------------------------------------------------------------------ fluxo completo sem Spark
def test_entradas_dos_modelos(rapido):
    inputs = pipeline.load_inputs(rapido["P"])
    assert len(inputs.train) == len(rapido["treino"]) and inputs.train["cnpj"].is_unique
    assert len(inputs.score_set) == len(inputs.panel.cells) * config.N_SECTORS
    assert inputs.blocks.notna().all() and len(inputs.blocks) == len(inputs.train)
    assert inputs.panel.n_months == N_MONTHS
    assert inputs.y.mean() == pytest.approx(rapido["treino"]["sobreviveu_24m"].mean())
    # as fontes extras só são lidas quando alguém pede as candidatas (ou quando há grupo adotado)
    assert (inputs.comercio is None) == (not features.ADOPTED_GROUPS)
    cand = pipeline.load_inputs(rapido["P"], candidates=True)
    assert cand.comercio is not None and set(features.ENTORNO_FEATURES) <= set(cand.train.columns)
    assert not cand.train[cand.store.candidates].isna().any().any()
    assert pipeline.graph_inputs(inputs, use_gnn=False) == (None, None)
    node_x, adj = pipeline.graph_inputs(inputs, use_gnn=True)
    assert node_x.shape[:2] == (N_MONTHS, len(inputs.panel.cells)) and adj.shape[0] == len(inputs.panel.cells)


def test_teto_teorico_so_existe_com_a_verdade_do_simulador(rapido):
    inputs = pipeline.load_inputs(rapido["P"])
    rng = np.random.default_rng(0)
    # "verdade" de mentira: a probabilidade real é o próprio desfecho com ruído, então o teto é alto
    verdade = pd.DataFrame({"cnpj": inputs.train["cnpj"],
                            "p_local_real": inputs.y * 0.5 + rng.uniform(0, 0.5, len(inputs.train))})
    cv = pipeline.spatial_cv(inputs, None, None, verdade)
    assert cv["teto_auc"] > 0.9 > cv["gbdt"]["auc"] and "gnn" not in cv
    assert set(cv["_res"]["oof"]) == {"gbdt", "setor"} and len(cv["_res"]["folds"]) == len(inputs.train)
    assert pipeline.spatial_cv(inputs, None, None)["teto_auc"] is None


def test_pipeline_do_extrato_ao_contrato_do_app(rapido, monkeypatch):
    P, serving = rapido["P"], rapido["serving"]
    chamadas = []
    monkeypatch.setattr(pipeline, "stage_landing", lambda source, P: chamadas.append("landing"))
    monkeypatch.setattr(pipeline, "stage_lakehouse", lambda P: chamadas.append("lakehouse"))
    pipeline.run("real", serving_dir=serving, use_gnn=False)
    assert chamadas == ["landing", "lakehouse"]             # sem --skip-lake as duas etapas rodam, nessa ordem

    meta = json.loads((serving / "meta.json").read_text())
    hexes = json.loads((serving / "hexes.json").read_text())
    geo = json.loads((serving / "grid.geojson").read_text())
    scores = json.loads((serving / "scores.json").read_text())
    details = json.loads((serving / "details.json").read_text())
    n = meta["grade"]["hexagonos"]

    # grade, contexto e vetores de score alinhados pela posição
    assert n == len(hexes) == len(geo["features"]) and [f["id"] for f in geo["features"]] == list(range(n))
    assert [f["properties"]["h3"] for f in geo["features"]] == [h["h3"] for h in hexes]
    assert set(scores) == set(details) == set(config.SECTOR_KEYS) == {s["key"] for s in meta["setores"]}
    for key in config.SECTOR_KEYS:
        sc = scores[key]
        assert all(len(v) == n for v in sc.values()) and len(details[key]) == n
        com_indice = [i for i, v in enumerate(sc["oportunidade"]) if v is not None]
        assert sorted(sc["posicao"][i] for i in com_indice) == list(range(1, len(com_indice) + 1))
        assert all((sc["sobrevivencia"][i] is None) == (sc["oportunidade"][i] is None) for i in range(n))
    # o que não tem fonte neste landing sai nulo e é declarado
    assert hexes[0]["renda_r1"] is None and hexes[0]["empregos_r1"] is None and hexes[0]["pop_r1"] > 0
    assert meta["dados"]["fontes_ausentes"] == ["Acesso a transporte", "Perfil dos moradores", "Renda do público"]
    assert [f["key"] for f in meta["fatores"]] == ["concorrencia", "populacao", "empregos", "comercio", "rotatividade"]
    assert len(details["farmacia"][0]["fatores"]) == len(meta["fatores"])
    assert len(details["farmacia"][0]["serie"]) == len(meta["serie_labels"])
    assert meta["dados"]["referencia"] == "2026-11" and meta["dados"]["referencia_label"] == "novembro de 2026"
    assert meta["dados"]["modo"] == "real" and "este recorte não usa renda" in meta["dados"]["aviso"]

    # métricas: as da validação espacial, gravadas também para o --skip-cv
    salvas = json.loads((P["ml"] / "metricas.json").read_text())
    modelo = meta["modelo"]
    assert modelo["campeao"] == "gbdt" and modelo["gnn"] is None and modelo["n_treino"] == len(rapido["treino"])
    assert modelo["gbdt"]["auc"] == round(salvas["gbdt"]["auc"], 4)
    assert {"auc_dp", "pr_auc_fechamento", "ece", "auc_setor_ano"} <= set(modelo["gbdt"])
    assert set(salvas["por_setor"]) == set(config.SECTOR_KEYS) and "_res" not in salvas
    assert (P["ml"] / "scores.parquet").exists() and (P["ml"] / "treino.parquet").exists()

    # o app sobe em cima desses arquivos
    import app as geoscore_app
    store = geoscore_app.Store(serving)
    resumo = store.hex_summary(700, "farmacia")
    assert resumo["h3"] == hexes[700]["h3"] and resumo["concorrentes"] == scores["farmacia"]["concorrentes"][700]


def test_skip_lake_e_skip_cv_reaproveitam_a_execucao_anterior(rapido, monkeypatch, tmp_path):
    P = rapido["P"]
    if not (P["ml"] / "metricas.json").exists():          # rodando sozinho: faz a primeira execução aqui
        pipeline.run("real", skip_lake=True, serving_dir=tmp_path / "primeira", use_gnn=False)

    def proibido(*args, **kwargs):
        raise AssertionError("esta etapa não deveria rodar")

    for etapa in ("stage_landing", "stage_lakehouse", "extract_tables"):
        monkeypatch.setattr(pipeline, etapa, proibido)
    monkeypatch.setattr(evaluate, "cross_validate", proibido)
    (P["ml"] / "validacao.json").write_text(json.dumps({"resumo_app": {"auc_temporal": 0.5}}))
    try:
        pipeline.run("real", skip_cv=True, skip_lake=True, serving_dir=tmp_path, use_gnn=False)
    finally:
        (P["ml"] / "validacao.json").unlink()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["modelo"]["validacao"] == {"auc_temporal": 0.5}     # o resumo do estudo vai junto, se existir


def test_skip_lake_sem_execucao_anterior_e_amostra_pequena(rapido, monkeypatch, tmp_path):
    vazio = {k: tmp_path / k for k in ("landing", "lake", "ml")}
    monkeypatch.setattr(pipeline, "paths", lambda source: vazio)
    with pytest.raises(SystemExit, match="execução anterior"):
        pipeline.run("real", skip_lake=True, serving_dir=tmp_path / "s")

    monkeypatch.setattr(pipeline, "paths", lambda source: rapido["P"])
    monkeypatch.setattr(pipeline, "MIN_TRAIN_ROWS", 10**6)
    with pytest.raises(SystemExit, match="amostra"):
        pipeline.run("real", skip_lake=True, serving_dir=tmp_path / "s", use_gnn=False)


def test_landing_real_ausente_interrompe_com_instrucao(tmp_path):
    with pytest.raises(SystemExit, match=r"geoscore\.ingest"):
        pipeline.stage_landing("real", {"landing": tmp_path / "nada"})


# ------------------------------------------------------------------ estudo de validação
def test_cenarios_de_tratamento_da_situacao_inapta(projeto):
    est = projeto["est"]
    inaptas = (est["situacao_codigo"] == 4).sum()
    assert estudo.scenario_est(est, "inapta_encerra")["encerrada"].sum() == (est["situacao_codigo"] != 2).sum()
    assert estudo.scenario_est(est, "inapta_ativa")["encerrada"].sum() == (est["situacao_codigo"] == 8).sum()
    sem = estudo.scenario_est(est, "sem_inaptas")
    assert len(sem) == len(est) - inaptas and sem["encerrada"].sum() == (est["situacao_codigo"] == 8).sum()
    with pytest.raises(ValueError):
        estudo.scenario_est(est, "outro")


def test_estudo_de_validacao_de_ponta_a_ponta(rapido, tmp_path, monkeypatch):
    copia, md_path = tmp_path / "validacao.json", tmp_path / "docs" / "validacao.md"
    metricas = rapido["P"]["ml"] / "metricas.json"
    metricas.write_text('{"sentinela": true}')
    r = estudo.run("real", with_gnn=False, bootstrap=20, save_to=copia, report_to=md_path)
    # sem a rede de grafos o estudo não sobrescreve as métricas que o pipeline reaproveita
    assert metricas.read_text() == '{"sentinela": true}'
    metricas.unlink()
    assert json.loads(copia.read_text()) == json.loads((rapido["P"]["ml"] / "validacao.json").read_text())
    assert r["n_treino"] == len(rapido["treino"]) and r["data_de_corte"] == AS_OF

    # espaço, tempo e espaço-tempo com as mesmas métricas
    for bloco in (r["espacial"], r["temporal"], r["espaco_tempo"]):
        assert {"auc", "auc_dp", "pr_auc_fechamento", "brier", "ece", "auc_setor_ano"} <= set(bloco["gbdt"])
        assert "gnn" not in bloco and 0.3 < bloco["setor"]["auc"] < 0.7
    assert list(r["temporal"]["anos"]) == [str(a) for a in estudo.TEST_YEARS]
    assert len(r["calibracao_gbdt"]) == 10 and "mes_estado" in r["uma_variavel"]
    aucs = [v["auc"] for v in r["uma_variavel"].values()]
    assert aucs == sorted(aucs, reverse=True)             # da variável que mais explica para a que menos
    assert set(r["bootstrap"]) == {"gbdt_menos_setor", "temporal_gbdt_menos_setor"}

    # sensibilidade: a referência em NumPy reproduz o treino da gold, e os cenários mudam o rótulo no sentido certo
    sens = r["sensibilidade_inapta"]["cenarios"]
    par = sens["inapta_encerra"]["paridade_com_a_gold"]
    assert par["mesmas_linhas"] and par["maior_diferenca_relativa"] < 1e-5
    na_gold = pd.read_parquet(rapido["P"]["ml"] / "treino_base.parquet")
    assert not na_gold["h3"].isin(rapido["sem_contexto"]).any()        # e a paridade vale mesmo com eles de fora
    assert sens["inapta_ativa"]["taxa_sobrevivencia"] > sens["inapta_encerra"]["taxa_sobrevivencia"]
    assert sens["sem_inaptas"]["n_treino"] < sens["inapta_encerra"]["n_treino"] == sens["inapta_ativa"]["n_treino"]

    # candidatas: cada grupo com fonte é comparado com a base pela margem fixada
    assert set(r["candidatas"]) == {"entorno", "historico", "epoca", "local", "todas"}
    margem = scoring.CHALLENGER_MARGIN
    for c in r["candidatas"].values():
        assert c["passa_da_margem"] == (c["ganho_auc_espacial"] > margem)
        assert c["passa_sem_a_epoca"] == (c["ganho_auc_setor_ano"] > margem and c["ganho_auc_temporal"] > margem)
        assert c["recomendado"] == (c["passa_da_margem"] and c["passa_sem_a_epoca"])
        assert len(c["bootstrap_espacial"]["ic95"]) == 2 and "auc" in c["temporal"]
    assert set(r["grupos_recomendados"]) <= set(features.CANDIDATE_GROUPS)
    assert r["features"]["local"] == r["features"]["todas"] - 1          # "todas" soma o controle de época
    assert r["features"]["entorno"] == r["features"]["base"] + len(features.ENTORNO_FEATURES)
    assert set(r["resumo_app"]) >= {"auc_espacial", "auc_temporal", "auc_dentro_de_setor_e_ano", "ece"}
    json.dumps(r)                                       # tudo serializável

    # o relatório em Markdown sai do mesmo resultado, sem número copiado à mão
    md = md_path.read_text()
    for titulo in ("## 1. Validação espacial", "## 2. O mesmo modelo", "## 5. Sensibilidade do rótulo",
                   "## 6. Features candidatas", "## 7. Calibração", "## 8. Por setor"):
        assert titulo in md
    assert f"| Gradient boosting | {relatorio.n(r['espacial']['gbdt']['auc'])} |" in md
    assert "Rede de grafos (GraphSAGE)" not in md and "| Controle de época | 1 |" in md
    assert md.count("\n| 20") >= len(estudo.TEST_YEARS)          # uma linha por ano de teste

    # e as tabelas do README são reescritas entre os marcadores, sem tocar no resto do texto
    readme = "Antes.\n<!-- validacao:setores -->\ntabela velha\n<!-- /validacao:setores -->\nDepois."
    novo = relatorio.update_readme(readme, r)
    assert novo.startswith("Antes.\n<!-- validacao:setores -->\n| Setor |") and novo.endswith("-->\nDepois.")
    assert "tabela velha" not in novo and relatorio.update_readme(novo, r) == novo
    with pytest.raises(KeyError):
        relatorio.update_readme("<!-- validacao:inexistente -->x<!-- /validacao:inexistente -->", r)

    # cada etapa ficou gravada, com as previsões fora da amostra alinhadas às linhas de treino
    ml = rapido["P"]["ml"]
    assert r["etapas"] == ["espacial", "referencias", "temporal", "bootstrap", "sensibilidade", "candidatas"]
    assert r["bootstrap_reamostragens"] == 20
    pred = pd.read_parquet(ml / "validacao_previsoes.parquet")
    assert len(pred) == r["n_treino"] and {"cnpj", "fold", "esp_gbdt", "esp_setor", "tmp_gbdt"} <= set(pred.columns)
    assert pred["esp_gbdt"].notna().all() and pred["tmp_gbdt"].notna().sum() == sum(
        v["teste"] for v in r["temporal"]["anos"].values())

    # execução interrompida no meio das candidatas: --retomar refaz só o que falta
    parcial = json.loads((ml / "validacao_parcial.json").read_text())
    parcial["etapas"].remove("candidatas")
    del parcial["candidatas"]["todas"]
    (ml / "validacao_parcial.json").write_text(json.dumps(parcial))

    def proibido(*args, **kwargs):
        raise AssertionError("etapa já concluída não deveria rodar de novo")

    refeitos = []
    original = estudo._candidate
    monkeypatch.setattr(estudo, "_candidate", lambda nome, *a, **k: refeitos.append(nome) or original(nome, *a, **k))
    monkeypatch.setattr(pipeline, "spatial_cv", proibido)
    monkeypatch.setattr(evaluate, "single_feature_baselines", proibido)
    monkeypatch.setattr(estudo, "label_sensitivity", proibido)
    r2 = estudo.run("real", with_gnn=False, bootstrap=20, resume=True)
    assert refeitos == ["todas"] and r2["etapas"] == r["etapas"]
    assert r2["espacial"] == r["espacial"] and r2["uma_variavel"] == r["uma_variavel"]
    assert r2["candidatas"]["todas"]["espacial"]["auc"] == pytest.approx(r["candidatas"]["todas"]["espacial"]["auc"])
    assert r2["candidatas"]["entorno"] == r["candidatas"]["entorno"]

    # parcial de outros dados não é reaproveitado
    parcial["n_treino"] += 1
    (ml / "validacao_parcial.json").write_text(json.dumps(parcial))
    assert not estudo.Progress(ml, {"n_treino": r["n_treino"]}, r["n_treino"], resume=True).has("espacial")


def test_validacao_espacial_da_rede_so_e_reaproveitada_se_for_dos_mesmos_dados(tmp_path):
    P = {"ml": tmp_path}
    result = {"n_treino": 1000, "espacial": {"gbdt": {"auc_por_fold": [0.61, 0.62]}}}
    assert estudo.saved_gnn_cv(P, result) is None                       # o pipeline ainda não rodou
    gnn = {"auc": 0.617, "auc_dp": 0.01, "auc_setor_ano": 0.53, "auc_por_fold": [0.6, 0.63]}
    salvo = {"n_treino": 1000, "gbdt": {"auc_por_fold": [0.61, 0.62]}, "gnn": gnn}
    (tmp_path / "metricas.json").write_text(json.dumps(salvo))
    assert estudo.saved_gnn_cv(P, result) == gnn
    for mudanca in ({"n_treino": 999}, {"gbdt": {"auc_por_fold": [0.61, 0.6201]}},      # outra amostra, outro modelo
                    {"gnn": {"auc": 0.617}}):                                            # métricas do formato antigo
        (tmp_path / "metricas.json").write_text(json.dumps(salvo | mudanca))
        assert estudo.saved_gnn_cv(P, result) is None
    (tmp_path / "metricas.json").write_text(json.dumps({k: v for k, v in salvo.items() if k != "gnn"}))
    assert estudo.saved_gnn_cv(P, result) is None                       # validação feita sem a rede


def test_conjuntos_candidatos_com_e_sem_combinacoes(rapido):
    store = pipeline.load_inputs(rapido["P"], candidates=True).store
    completos, simples = estudo.arms(store), estudo.arms(store, combos=False)
    assert list(simples) == ["base", "entorno", "historico", "epoca"]
    assert list(completos) == [*simples, "local", "todas"]
    assert completos["todas"] == store.candidates and "epoca" not in completos["local"]
    assert all(conj[:len(simples["base"])] == simples["base"] for conj in completos.values())


def test_numeros_do_relatorio_em_portugues():
    assert relatorio.n(0.61512) == "0,615" and relatorio.n(None) == "—" and relatorio.n(0.5, 1) == "0,5"
    assert relatorio.signed(0.0017) == "+0,0017" and relatorio.signed(-0.0055) == "-0,0055"
    assert relatorio.pct(0.7854) == "78,5%" and relatorio.thousands(165905) == "165.905"
    assert relatorio.table(["a", "b"], [["1", "2"]]) == "| a | b |\n|---|---|\n| 1 | 2 |"
