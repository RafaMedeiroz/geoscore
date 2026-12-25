"""Features candidatas do entorno: precisam ser point-in-time como as demais.

O ponto delicado é o histórico de mortalidade, que usa o DESFECHO de outros negócios: ele só
pode aparecer 25 meses depois da abertura, quando já seria conhecido de verdade.
"""
import h3
import numpy as np
import pandas as pd
import pytest

from geoscore import config, entorno, features

CENTER = h3.latlng_to_cell(-23.5614, -46.6559, 8)
NEIGHBOR = sorted(h3.grid_ring(CENTER, 1))[0]
FAR = sorted(h3.grid_ring(CENTER, 3))[0]            # fora do anel 2 do centro
N_MONTHS = config.month_to_index("2020-01")
MARCO_2015 = config.month_to_index("2015-03")       # 182
VISIVEL = MARCO_2015 + entorno.OUTCOME_LAG          # primeiro mês em que o desfecho de março de 2015 é conhecido


@pytest.fixture(scope="module")
def ctx():
    cells = sorted(h3.grid_disk(CENTER, 3))
    return pd.DataFrame({"h3": cells, "bloco": [h3.cell_to_parent(c, 6) for c in cells], "populacao": 1000.0})


@pytest.fixture(scope="module")
def panel(ctx):
    vazio = pd.DataFrame({"cnpj": ["x"], "h3": [CENTER], "setor": ["farmacia"], "encerrada": [False],
                          "data_inicio_atividade": pd.to_datetime(["2010-01-01"]),
                          "data_situacao_cadastral": pd.to_datetime(["2010-01-01"])})
    return features.build_panel(vazio, ctx, N_MONTHS)


def _gold(rows):
    cols = ["h3", "segmento", "mes", "aberturas", "baixas", "nascimento_aberturas", "nascimento_baixas",
            "aberturas_falharam_24m"]
    df = pd.DataFrame(rows, columns=cols)
    df["mes"] = pd.to_datetime(df["mes"])
    return df


@pytest.fixture(scope="module")
def comercio(panel):
    fora_da_grade = h3.latlng_to_cell(-22.9, -47.06, 8)
    gold = _gold([
        (CENTER, "saude", "2000-01-01", 1, 0, -54, 0, 0),                 # aberto em 1995, ainda ativo
        (CENTER, "saude", "2015-03-01", 2, 0, 2 * MARCO_2015, 0, 1),      # um dos dois encerra antes de 24 meses
        (CENTER, "saude", "2016-01-01", 0, 1, 0, MARCO_2015, 0),
        (NEIGHBOR, "educacao", "2015-03-01", 1, 0, MARCO_2015, 0, 0),
        (FAR, "varejo_outros", "2015-03-01", 6, 0, 6 * MARCO_2015, 0, 0),
        (fora_da_grade, "saude", "2015-03-01", 50, 0, 50 * MARCO_2015, 0, 50),
    ])
    return entorno.comercio_from_gold(gold, panel.cells, panel.n_months)


def _row(source, t, cell, panel, setor="farmacia"):
    h = np.array([panel.cells.index(cell)])
    cols = source.columns(np.array([t]), h, np.array([config.SECTOR_KEYS.index(setor)]))
    return {k: float(v[0]) for k, v in cols.items()}


def test_composicao_do_entorno_le_so_o_que_ja_estava_aberto(panel, comercio):
    src = entorno.ComercioSource(panel, comercio)
    antes = _row(src, MARCO_2015 - 1, CENTER, panel)
    assert antes["com_total_r1"] == 1 and antes["com_r1_saude"] == 1     # só o de 1995

    t = config.month_to_index("2015-12")
    depois = _row(src, t, CENTER, panel)
    assert depois["com_r1_saude"] == 3 and depois["com_r1_educacao"] == 1 and depois["com_r1_varejo_outros"] == 0
    assert depois["com_total_r1"] == 4 and depois["com_aberturas_24m_r1"] == 3
    assert depois["com_por_mil_hab_r1"] == pytest.approx(4 / 7000 * 1e3)          # o centro e seis vizinhos
    assert depois["com_diversidade_r1"] == pytest.approx(-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)))
    # idade média em anos: o de 1995 nasceu 54 meses antes do histórico; os outros três, em março de 2015
    assert depois["com_idade_media_r1"] == pytest.approx((4 * t - (-54 + 3 * MARCO_2015)) / 4 / 12)

    assert _row(src, t + 1, CENTER, panel)["com_r1_saude"] == 2          # a baixa de janeiro de 2016
    assert _row(src, t, NEIGHBOR, panel)["com_total_r1"] == 4            # o vizinho enxerga o centro no anel 1
    assert _row(src, t, FAR, panel)["com_total_r1"] == 6                 # e o hexágono distante não enxerga nenhum


def test_historico_de_mortalidade_espera_o_desfecho_ser_conhecido(panel, comercio):
    src = entorno.ComercioSource(panel, comercio)
    # Até 24 meses depois da abertura, o encerramento precoce de março de 2015 não pode aparecer.
    for t in (MARCO_2015, MARCO_2015 + 12, VISIVEL - 1):
        assert _row(src, t, CENTER, panel)["hist_falha_24m_com_r1"] == 0
    # A partir daí: 1 de 3 aberturas do entorno falhou, suavizado para a taxa da cidade no mês (1 de 9).
    k = entorno.SMOOTH_COMERCIO
    assert _row(src, VISIVEL, CENTER, panel)["hist_falha_24m_com_r1"] == pytest.approx((1 + k / 9) / (3 + k))
    assert _row(src, VISIVEL, FAR, panel)["hist_falha_24m_com_r1"] == pytest.approx((0 + k / 9) / (6 + k))
    # E sai da janela de cinco anos.
    fim = VISIVEL + entorno.HIST_WINDOW
    if fim < panel.n_months:
        assert _row(src, fim, CENTER, panel)["hist_falha_24m_com_r1"] == 0


def test_historico_do_mesmo_setor_no_anel_2(ctx):
    rows = [   # cnpj, h3, setor, abertura, encerrada, data da situação
        ("fechou_cedo", CENTER, "farmacia", "2015-03-10", True, "2016-01-05"),
        ("durou", NEIGHBOR, "farmacia", "2015-03-12", True, "2019-06-20"),
        ("outro_setor", CENTER, "restaurante", "2015-03-02", True, "2015-08-02"),
    ] + [(f"longe{i}", FAR, "farmacia", "2015-03-05", False, "2015-03-05") for i in range(8)]
    est = pd.DataFrame(rows, columns=["cnpj", "h3", "setor", "data_inicio_atividade", "encerrada",
                                      "data_situacao_cadastral"])
    for c in ("data_inicio_atividade", "data_situacao_cadastral"):
        est[c] = pd.to_datetime(est[c])
    panel = features.build_panel(est, ctx, N_MONTHS)
    src = entorno.HistoricoSource(panel, est)
    assert src.features == ["hist_falha_24m_setor_r2"]

    get = lambda t, cell, setor: _row(src, t, cell, panel, setor)["hist_falha_24m_setor_r2"]   # noqa: E731
    assert get(VISIVEL - 1, CENTER, "farmacia") == 0
    k = entorno.SMOOTH_SETOR
    # farmácias no anel 2 do centro: 1 falha em 2 aberturas; na cidade, 1 em 10
    assert get(VISIVEL, CENTER, "farmacia") == pytest.approx((1 + k * 0.1) / (2 + k))
    assert get(VISIVEL, FAR, "farmacia") == pytest.approx((0 + k * 0.1) / (8 + k))
    assert get(VISIVEL, CENTER, "restaurante") == pytest.approx(1.0)     # o único restaurante falhou
    assert get(VISIVEL, CENTER, "academia") == 0                         # setor sem nenhuma abertura


def test_candidatas_nao_entram_no_modelo_sem_serem_adotadas(panel, comercio):
    est = pd.DataFrame({"cnpj": ["a"], "h3": [CENTER], "setor": ["farmacia"], "encerrada": [False],
                        "data_inicio_atividade": pd.to_datetime(["2012-01-01"]),
                        "data_situacao_cadastral": pd.to_datetime(["2012-01-01"])})
    fontes = [entorno.ComercioSource(panel, comercio), entorno.HistoricoSource(panel, est)]
    store = features.FeatureStore(panel, fontes)
    simples = features.FeatureStore(panel)

    adotadas = {c for g in features.ADOPTED_GROUPS for c in features.CANDIDATE_GROUPS[g]}
    base = [c for c in simples.features if c in features.BASE_FEATURES]
    # sem fonte extra, a única candidata é o controle de época, que sai do próprio mês de estado
    assert set(simples.candidates) == set(base) | {"epoca"}
    assert set(store.features) == set(base) | adotadas
    assert set(store.candidates) == set(base) | set(features.ENTORNO_FEATURES) | set(features.HISTORICO_FEATURES) \
        | {"epoca"}

    score = features.build_scoring_set(store, candidates=True)
    assert list(score.columns[4:]) == store.candidates and not score[store.candidates].isna().any().any()
    assert list(features.build_scoring_set(store).columns[4:]) == store.features
    assert score["epoca"].nunique() == 1 and score["epoca"].iat[0] == panel.n_months - 1   # constante ao escorar


def test_painel_do_comercio_precisa_casar_com_o_painel_dos_setores(panel, comercio):
    curto = entorno.Comercio(**{k: v[:-1] for k, v in vars(comercio).items()})
    with pytest.raises(ValueError, match="mesmos meses"):
        entorno.ComercioSource(panel, curto)
