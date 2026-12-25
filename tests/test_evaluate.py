"""Métricas e desenhos de validação: o que cada número da tabela do README de fato mede."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from geoscore import config
from geoscore.models import evaluate, gbdt


def _frame(n=6000, seed=0):
    """Aberturas de 2012 a 2024 em 40 blocos; `sinal` explica o rótulo, `ruido` não."""
    rng = np.random.default_rng(seed)
    mes = rng.integers(config.month_to_index("2011-12"), config.month_to_index("2024-11") + 1, n)
    sinal, ruido = rng.normal(size=n), rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.8 + 1.5 * sinal)))).astype(int)
    df = pd.DataFrame({"setor_idx": rng.integers(0, 3, n), "mes_estado": mes, "hex_idx": rng.integers(0, 200, n),
                       "sinal": sinal, "ruido": ruido, "sobreviveu_24m": y})
    df["bloco"] = "b" + (df["hex_idx"] // 5).astype(str)
    return df


def test_auc_rapido_e_o_mesmo_do_scikit_learn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.round(rng.uniform(size=500) + 0.2 * y, 1)          # arredondado: muitos empates
    assert evaluate.fast_auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert np.isnan(evaluate.fast_auc(np.ones(5), np.arange(5)))


def test_auc_estratificado_ignora_o_nivel_do_estrato():
    # A previsão só sabe em que estrato a linha está: separa bem no conjunto, nada dentro de cada estrato.
    y = np.array([1] * 9 + [0] + [1] + [0] * 9)
    p = np.array([0.9] * 10 + [0.1] * 10)
    strata = np.array([0] * 10 + [1] * 10)
    assert roc_auc_score(y, p) > 0.8
    assert evaluate.stratified_auc(y, p, strata) == pytest.approx(0.5)
    # Se a ordem dentro de cada estrato é perfeita, o AUC estratificado é 1.
    p_bom = p + np.where(y == 1, 0.05, -0.05)
    assert evaluate.stratified_auc(y, p_bom, strata) == pytest.approx(1.0)


def test_calibracao_previsto_contra_observado():
    y = np.array([0, 1] * 50)
    assert evaluate.ece(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert evaluate.ece(y, np.full(100, 0.8)) == pytest.approx(0.3)
    table = evaluate.calibration_table(y, np.linspace(0, 1, 100), bins=4)
    assert [r["n"] for r in table] == [25] * 4
    assert table[0]["previsto"] < table[-1]["previsto"]


def test_metricas_trazem_dispersao_entre_folds_e_precisao_media_do_encerramento():
    df = _frame()
    y, p = df["sobreviveu_24m"].to_numpy(), 1 / (1 + np.exp(-df["sinal"].to_numpy()))
    folds = evaluate.spatial_folds(df["bloco"])
    m = evaluate.metrics(y, p, folds, evaluate.sector_year(df))

    por_fold = [roc_auc_score(y[folds == k], p[folds == k]) for k in range(evaluate.N_FOLDS)]
    assert m["auc"] == pytest.approx(np.mean(por_fold)) and m["auc_dp"] == pytest.approx(np.std(por_fold, ddof=1))
    assert m["auc_min"] == pytest.approx(min(por_fold)) and m["auc_max"] == pytest.approx(max(por_fold))
    fechamento = [average_precision_score(1 - y[folds == k], 1 - p[folds == k]) for k in range(evaluate.N_FOLDS)]
    assert m["pr_auc_fechamento"] == pytest.approx(np.mean(fechamento))
    assert m["pr_auc_fechamento"] < m["pr_auc"]               # a classe rara parte de um piso bem mais baixo
    assert 0.5 < m["auc_setor_ano"] < 1 and 0 <= m["ece"] < 0.5


def test_ano_de_abertura_vem_do_mes_seguinte_ao_mes_de_estado():
    idx = config.month_to_index
    got = evaluate.cohort_year(np.array([idx("2019-12"), idx("2020-01"), idx("2020-11"), idx("2020-12")]))
    assert got.tolist() == [2020, 2020, 2020, 2021]


def test_validacao_temporal_so_treina_com_desfecho_ja_conhecido():
    idx = config.month_to_index
    mes_estado = np.array([idx("2016-11"), idx("2016-12"), idx("2018-06"), idx("2018-12"), idx("2019-11"),
                           idx("2019-12")])
    (ano, treino, teste), = evaluate.temporal_splits(mes_estado, [2019])
    assert ano == 2019
    # abriu em dez/2016: 24 meses completos antes de jan/2019. Abriu em jan/2017: ainda não.
    assert treino.tolist() == [True, False, False, False, False, False]
    assert teste.tolist() == [False, False, False, True, True, False]      # aberturas de jan a dez de 2019
    assert not (treino & teste).any()


def test_validacao_temporal_e_espaco_temporal_em_dado_com_sinal():
    df = _frame(12000)
    anos = (2018, 2019, 2020)
    res = evaluate.temporal_validate(df, anos, features=["setor_idx", "sinal", "ruido"], verbose=False)
    assert list(res["anos"]) == ["2018", "2019", "2020"] and set(res["gbdt"]["auc_por_ano"]) == set(res["anos"])
    assert res["gbdt"]["auc"] > 0.75 > res["setor"]["auc"]
    ano = evaluate.cohort_year(df["mes_estado"].to_numpy())
    assert set(ano[res["avaliadas"]]) == set(anos)
    assert sum(v["teste"] for v in res["anos"].values()) == res["avaliadas"].sum()

    folds = evaluate.spatial_folds(df["bloco"])
    et = evaluate.temporal_validate(df, anos, features=["setor_idx", "sinal"], spatial=folds, verbose=False)
    for i, a in enumerate(anos):                  # cada ano é testado em um único fold espacial
        assert set(folds[et["avaliadas"] & (ano == a)]) == {i % evaluate.N_FOLDS}
    assert et["avaliadas"].sum() < res["avaliadas"].sum() and et["gbdt"]["auc"] > 0.7
    with pytest.raises(ValueError, match="linhas suficientes"):
        evaluate.temporal_validate(df.head(500), anos, features=["setor_idx", "sinal"], verbose=False)


def test_referencia_de_uma_variavel_separa_sinal_de_ruido():
    df = _frame(3000)
    folds = evaluate.spatial_folds(df["bloco"])
    uma = evaluate.single_feature_baselines(df, folds, ["sinal", "ruido"])
    assert uma["sinal"]["auc"] > 0.75 and abs(uma["ruido"]["auc"] - 0.5) < 0.05
    com_setor = evaluate.single_feature_baselines(df, folds, ["ruido"], with_sector=True)
    assert abs(com_setor["ruido"]["auc"] - 0.5) < 0.06


def test_bootstrap_por_blocos_da_diferenca_de_auc():
    df = _frame(3000)
    y = df["sobreviveu_24m"].to_numpy()
    folds, blocos = evaluate.spatial_folds(df["bloco"]), df["bloco"].to_numpy()
    bom, ruim = df["sinal"].to_numpy(), df["ruido"].to_numpy()
    ganho = evaluate.bootstrap_diff(y, bom, ruim, folds, blocos, n=100)
    assert ganho["ic95"][0] > 0.15 and ganho["prob_maior_que_zero"] == 1.0 and ganho["reamostragens"] == 100
    assert ganho["ic95"][0] < ganho["diferenca"] < ganho["ic95"][1]
    empate = evaluate.bootstrap_diff(y, bom, bom, folds, blocos, n=20)
    assert empate["diferenca"] == 0 and empate["ic95"] == [0.0, 0.0]


def test_gradient_boosting_guarda_as_colunas_do_treino():
    df = _frame(1500)
    model = gbdt.fit(df, features=["sinal", "setor_idx"], max_iter=20, early_stopping=False)
    assert model.colunas_ == ["sinal", "setor_idx"]
    embaralhado = df[["ruido", "setor_idx", "hex_idx", "sinal"]]            # outra ordem e colunas a mais
    assert np.allclose(gbdt.predict(model, embaralhado), gbdt.predict(model, df))
    assert roc_auc_score(df["sobreviveu_24m"], gbdt.predict(model, df)) > 0.75
