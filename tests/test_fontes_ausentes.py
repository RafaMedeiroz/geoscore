"""O landing real ainda não tem renda, empregos nem transporte: o modelo precisa seguir sem eles."""
import numpy as np
import pandas as pd

from geoscore import config, features, grid, scoring
from geoscore.models import gbdt


def _store(with_extras: bool, with_perfil: bool = False) -> features.FeatureStore:
    g = grid.build_grid().head(400).reset_index(drop=True)
    rng = np.random.default_rng(0)
    ctx = pd.DataFrame({"h3": g["h3"], "bloco": g["bloco"], "populacao": rng.integers(0, 9000, len(g)).astype(float),
                        "enderecos_nao_residenciais": rng.integers(0, 300, len(g)).astype(float)})
    if with_extras:
        ctx["renda_pc"], ctx["empregos"], ctx["dist_estacao_km"] = 3000.0, 500.0, 1.2
        ctx["publico_alvo_pct"], ctx["pib_pc"], ctx["salario_medio"] = 22.0, 60000.0, 3100.0
    else:   # é assim que a silver.hex_contexto chega sem fontes complementares
        for c in ("renda_pc", "empregos", "dist_estacao_km", "publico_alvo_pct", "pib_pc", "salario_medio"):
            ctx[c] = np.nan
    months = pd.date_range(config.HISTORY_START + "-01", periods=config.month_to_index(config.SNAPSHOT), freq="MS")
    gold = pd.DataFrame([(h, s, m, 0, 0, 2) for h in g["h3"].head(30) for s in config.SECTOR_KEYS[:2] for m in months],
                        columns=["h3", "setor", "mes", "aberturas", "baixas", "conc_r0"])
    perfil = None
    if with_perfil:     # contagens do Censo por hexágono, como na silver.hex_perfil; os 50 últimos sem moradores
        pessoas = np.r_[rng.integers(200, 9000, len(g) - 50), np.zeros(50)].astype(float)
        dom = np.ceil(pessoas / 2.8)
        perfil = pd.DataFrame({"h3": g["h3"], "pessoas": pessoas, "idade_0_14": pessoas * 0.18, "idade_15_29": pessoas * 0.22,
                               "idade_30_59": pessoas * 0.42, "idade_60_mais": pessoas * 0.18, "dom_ocupados": dom,
                               "dom_1_2_moradores": dom * 0.45, "dom_casa": dom * 0.7, "dom_condominio": dom * 0.05,
                               "dom_apartamento": dom * 0.25, "dom_cortico": dom * 0.0})
    return features.FeatureStore(features.panel_from_gold(gold, ctx, perfil))


def test_features_sem_fonte_saem_do_modelo():
    completo, real = _store(True), _store(False)
    assert completo.unavailable == features.PROFILE_FEATURES       # o perfil do Censo só vem do landing real
    assert real.unavailable == ["renda_pc", "renda_r1", "publico_alvo_pct", "pib_pc", "salario_medio",
                                "empregos_r1", "dist_estacao_km"] + features.PROFILE_FEATURES
    assert "nao_residenciais_r1" in real.features and "pop_r1" in real.features
    assert set(features.active_groups(real.features)) == {"concorrencia", "populacao", "empregos", "comercio", "rotatividade"}

    x_real, names = features.node_features(real)
    x_full, _ = features.node_features(completo)
    assert x_real.shape[2] == x_full.shape[2] - 5 and not np.isnan(x_real).any()
    assert "log_renda" not in names and "log_nao_residenciais" in names


def test_treino_escoragem_e_explicacao_sem_fontes_complementares():
    store = _store(False)
    score = features.build_scoring_set(store)
    assert list(score.columns[4:]) == store.features and not score[store.features].isna().any().any()

    rng = np.random.default_rng(1)
    train = score.sample(3000, replace=True, random_state=1).reset_index(drop=True)
    train["sobreviveu_24m"] = (rng.uniform(size=len(train)) < 0.4 + 0.4 * (train["pop_r1"] > train["pop_r1"].median())).astype(int)
    model = gbdt.fit(train, max_iter=30, early_stopping=False)
    p = gbdt.predict(model, score)
    scores = scoring.build_scores(score, p, p, "gbdt")
    assert scores["elegivel"].any() and scores.loc[scores["elegivel"], "oportunidade"].between(0, 100).all()
    contrib = scoring.group_contributions(model, score, scores["elegivel"].to_numpy())
    assert list(contrib.columns) == ["concorrencia", "populacao", "empregos", "comercio", "rotatividade"]
    assert np.isfinite(contrib.to_numpy()).all()


def test_perfil_do_censo_entra_quando_o_landing_tem():
    store = _store(False, with_perfil=True)
    assert set(features.PROFILE_FEATURES) <= set(store.features)
    assert "perfil" in features.active_groups(store.features)
    st = store.panel.static
    assert not st[features.PROFILE_FEATURES].isna().any().any()      # entorno vazio recebe a mediana da grade
    assert np.allclose(st["pct_60_mais"], 18.0) and np.allclose(st["pct_apartamento"], 25.0, atol=0.5)
    names = features.node_features(store)[1]
    assert "apartamentos" in names and "idosos" in names


def test_hexagono_sem_endereco_tem_populacao_zero():
    # Áreas sem nenhum endereço (mata, represa) não aparecem no contexto do lakehouse: são zero, não a mediana.
    g = grid.build_grid().head(60).reset_index(drop=True)
    ctx = pd.DataFrame({"h3": g["h3"], "bloco": g["bloco"], "populacao": 4000.0, "enderecos_nao_residenciais": 50.0,
                        "renda_pc": 3000.0})
    ctx.loc[:9, ["populacao", "enderecos_nao_residenciais", "renda_pc"]] = np.nan
    st = features._static_features(ctx, g["h3"].tolist())
    assert (st["populacao"].iloc[:10] == 0).all() and (st["populacao"].iloc[10:] == 4000).all()
    assert st["pop_r1"].max() <= 7 * 4000 and st["nao_residenciais_r1"].max() <= 7 * 50
    assert (st["renda_pc"] == 3000).all()       # indicador: a mediana preenche
