"""As features precisam ser point-in-time: nenhuma linha de treino pode enxergar o futuro."""
import h3
import numpy as np
import pandas as pd
import pytest

from geoscore import config, features, grid


@pytest.fixture(scope="module")
def ctx():
    g = grid.build_grid()
    return pd.DataFrame({
        "h3": g["h3"], "bloco": g["bloco"], "populacao": 5000, "renda_pc": 3000.0,
        "empregos": 1000, "dist_estacao_km": 1.0,
    })


def _est(rows):
    df = pd.DataFrame(rows, columns=["cnpj", "h3", "setor", "data_inicio_atividade",
                                     "situacao_cadastral", "data_situacao_cadastral"])
    for c in ("data_inicio_atividade", "data_situacao_cadastral"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_concorrencia_usa_apenas_o_mes_anterior(ctx):
    center = ctx["h3"].iloc[len(ctx) // 2]
    neighbor = next(c for c in h3.grid_disk(center, 1) if c != center and c in set(ctx["h3"]))
    est = _est([
        # abriu antes e segue ativo: conta como concorrente
        ("a", center, "farmacia", "2015-03-10", "ATIVA", "2015-03-10"),
        # abriu antes e deu baixa antes: não conta
        ("b", center, "farmacia", "2014-01-05", "BAIXADA", "2016-06-20"),
        # vizinho ativo: conta no anel 1, não no hexágono
        ("c", neighbor, "farmacia", "2016-02-01", "ATIVA", "2016-02-01"),
        # outro setor no mesmo hexágono: não é concorrente direto
        ("d", center, "academia", "2016-02-01", "ATIVA", "2016-02-01"),
        # o estabelecimento avaliado
        ("alvo", center, "farmacia", "2018-05-15", "ATIVA", "2018-05-15"),
        # abriu no MESMO mês do alvo e depois dele: é futuro, não pode contar
        ("e", center, "farmacia", "2018-05-20", "ATIVA", "2018-05-20"),
        ("f", center, "farmacia", "2019-01-10", "ATIVA", "2019-01-10"),
    ])
    store = features.FeatureStore(features.build_panel(est, ctx))
    row = features.build_training_set(est, store).set_index("cnpj").loc["alvo"]

    assert row["conc_r0"] == 1                      # só "a"
    assert row["conc_r1"] == 2                      # "a" + vizinho "c"
    assert row["ativos_r1_academia"] == 1
    assert row["ativos_total_r1"] == 3
    assert row["mes_estado"] == config.month_to_index("2018-04")


def test_rotulo_de_sobrevivencia(ctx):
    cell = ctx["h3"].iloc[100]
    est = _est([
        ("fechou_cedo", cell, "pet_shop", "2015-01-10", "BAIXADA", "2016-06-01"),   # 17 meses
        ("fechou_tarde", cell, "pet_shop", "2015-01-10", "BAIXADA", "2018-01-10"),  # 36 meses
        ("ativo", cell, "pet_shop", "2015-01-10", "ATIVA", "2015-01-10"),
        ("recente", cell, "pet_shop", "2026-01-10", "ATIVA", "2026-01-10"),         # sem 24 meses observados
        ("antigo", cell, "pet_shop", "2005-01-10", "ATIVA", "2005-01-10"),          # antes da janela de treino
    ])
    store = features.FeatureStore(features.build_panel(est, ctx))
    train = features.build_training_set(est, store).set_index("cnpj")

    assert train.loc["fechou_cedo", "sobreviveu_24m"] == 0
    assert train.loc["fechou_tarde", "sobreviveu_24m"] == 1
    assert train.loc["ativo", "sobreviveu_24m"] == 1
    assert "recente" not in train.index and "antigo" not in train.index


def test_painel_fecha_a_conta(ctx):
    cell = ctx["h3"].iloc[100]
    est = _est([
        ("a", cell, "farmacia", "2010-01-10", "BAIXADA", "2012-01-10"),
        ("b", cell, "farmacia", "2011-01-10", "ATIVA", "2011-01-10"),
    ])
    panel = features.build_panel(est, ctx)
    i = panel.cells.index(cell)
    s = config.SECTOR_KEYS.index("farmacia")
    assert panel.ativos[config.month_to_index("2011-06"), i, s] == 2
    assert panel.ativos[config.month_to_index("2012-01"), i, s] == 1
    assert panel.ativos[-1].sum() == 1
    assert (panel.ativos >= 0).all()


def test_escoragem_cobre_toda_a_grade(ctx):
    est = _est([("a", ctx["h3"].iloc[0], "farmacia", "2015-01-10", "ATIVA", "2015-01-10")])
    store = features.FeatureStore(features.build_panel(est, ctx))
    score = features.build_scoring_set(store)
    assert len(score) == len(ctx) * config.N_SECTORS
    assert "nao_residenciais_r1" in store.unavailable        # este contexto de teste não traz a coluna
    assert not score[store.features].isna().any().any()
    assert set(score["mes_estado"]) == {config.month_to_index(config.SNAPSHOT) - 1}
