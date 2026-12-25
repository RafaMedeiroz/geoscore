"""Validação dos modelos: no espaço, no tempo e contra referências simples.

Hexágonos vizinhos são parecidos. Se treino e teste forem sorteados linha a linha, o modelo
é avaliado em lugares que praticamente já viu e a métrica sai otimista. Por isso a validação
principal é ESPACIAL: cada fold de teste é um conjunto de blocos H3 inteiros (~36 km² cada),
que nunca aparecem no treino.

Ela não responde a tudo. O produto é usado para prever o futuro, então há também a validação
TEMPORAL (treina com o que já tinha desfecho conhecido em 1º de janeiro de um ano e prevê as
aberturas daquele ano) e a combinação das duas. Completam o quadro: intervalo entre folds,
bootstrap por blocos da diferença entre modelos, calibração e referências de uma variável só.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .. import config
from . import gbdt, gnn

N_FOLDS = 5
LABEL = "sobreviveu_24m"
# Meses entre a abertura e o momento em que o desfecho de 24 meses é conhecido com certeza
# (730 dias contados de qualquer dia do mês de abertura terminam, no máximo, 24 meses depois).
LABEL_LAG_MONTHS = 25
# Um ano de teste só é avaliado com pelo menos este tanto de linhas de treino e de teste.
MIN_TRAIN_ROWS, MIN_TEST_ROWS = 1000, 100


def spatial_folds(blocks: pd.Series, n_folds: int = N_FOLDS, seed: int = 42) -> np.ndarray:
    """Número do fold de cada linha; todas as linhas de um bloco ficam no mesmo fold."""
    unique = np.array(sorted(blocks.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    fold_of = {b: i % n_folds for i, b in enumerate(unique)}
    return blocks.map(fold_of).to_numpy()


def cohort_year(mes_estado: np.ndarray) -> np.ndarray:
    """Ano de abertura de cada linha. `mes_estado` é o mês ANTERIOR à abertura, em índice."""
    y0, m0 = (int(x) for x in config.HISTORY_START.split("-"))
    return (y0 * 12 + (m0 - 1) + np.asarray(mes_estado) + 1) // 12


def sector_year(train: pd.DataFrame) -> np.ndarray:
    """Estrato setor × ano de abertura de cada linha."""
    return train["setor_idx"].to_numpy() * 10_000 + cohort_year(train["mes_estado"].to_numpy())


# ------------------------------------------------------------------------------ métricas
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC pela soma dos postos (Mann-Whitney). NaN se só há uma classe."""
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((rankdata(p)[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _groups(labels: np.ndarray) -> list[np.ndarray]:
    """Posições das linhas de cada valor distinto de `labels`."""
    indices = pd.Series(np.arange(len(labels))).groupby(np.asarray(labels)).indices
    return [np.asarray(idx) for idx in indices.values()]


def stratified_auc(y: np.ndarray, p: np.ndarray, strata: np.ndarray) -> float:
    """AUC DENTRO de cada estrato, ponderado pelo número de pares (positivo, negativo).

    Com estrato = setor × ano de abertura, só conta acertar a ordem entre negócios do mesmo
    setor abertos no mesmo ano: saber que 2020 foi um ano ruim, ou que farmácia dura mais que
    restaurante, não rende nada aqui. Não é uma medida pura do LOCAL: o mês dentro do ano
    ainda conta, e uma referência que só conhece o calendário fica um pouco acima de 0,5.
    """
    y, p = np.asarray(y), np.asarray(p)
    num = den = 0.0
    for idx in _groups(strata):
        pairs = float(y[idx].sum()) * float(len(idx) - y[idx].sum())
        if pairs > 0:
            num += pairs * fast_auc(y[idx], p[idx])
            den += pairs
    return float(num / den) if den else float("nan")


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Previsto contra observado em faixas com o mesmo número de linhas (decis da previsão)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p, kind="stable")
    return [{"n": len(chunk), "previsto": float(np.mean(p[chunk])), "observado": float(np.mean(y[chunk]))}
            for chunk in np.array_split(order, bins) if len(chunk)]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Erro de calibração esperado: média de |previsto − observado| nas faixas, ponderada por linhas."""
    table = calibration_table(y, p, bins)
    return float(sum(r["n"] * abs(r["previsto"] - r["observado"]) for r in table) / max(len(y), 1))


def metrics(y: np.ndarray, p: np.ndarray, folds: np.ndarray, strata: np.ndarray | None = None) -> dict:
    """Métricas de um vetor de previsões fora da amostra.

    AUC e precisão média são a MÉDIA dos folds, e o desvio-padrão e os extremos entre folds vêm
    junto. Juntar as previsões de todos os folds em um único AUC mistura dois efeitos: ordenar
    bem dentro de uma região e acertar o nível entre regiões; este último varia de fold para
    fold e distorce a comparação. Brier, log loss e ECE são calculados sobre todas as linhas.

    Há duas precisões médias porque as classes são desbalanceadas (cerca de 4 em 5 sobrevivem):
    `pr_auc` trata sobreviver como a classe positiva e parte de um piso alto, a taxa de
    sobrevivência; `pr_auc_fechamento` trata o ENCERRAMENTO como positivo, que é o evento raro
    e o que interessa detectar, e parte de um piso de cerca de 0,2.
    """
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    ks = [k for k in np.unique(folds) if 0 < y[folds == k].mean() < 1]
    auc = [float(roc_auc_score(y[folds == k], p[folds == k])) for k in ks]
    pr = [float(average_precision_score(y[folds == k], p[folds == k])) for k in ks]
    pr_neg = [float(average_precision_score(1 - y[folds == k], 1 - p[folds == k])) for k in ks]
    out = {
        "auc": float(np.mean(auc)),
        "auc_dp": float(np.std(auc, ddof=1)) if len(auc) > 1 else 0.0,
        "auc_min": float(np.min(auc)),
        "auc_max": float(np.max(auc)),
        "pr_auc": float(np.mean(pr)),
        "pr_auc_fechamento": float(np.mean(pr_neg)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p)),
        "ece": ece(y, p),
        "auc_por_fold": auc,
        "pr_auc_fechamento_por_fold": pr_neg,
    }
    if strata is not None:
        # Dentro do fold também: cada fold tem o seu modelo, e comparar previsões de modelos
        # diferentes devolveria ao número a diferença de nível entre regiões.
        _, combined = np.unique(np.stack([np.asarray(folds), np.asarray(strata)]), axis=1, return_inverse=True)
        out["auc_setor_ano"] = stratified_auc(y, p, np.ravel(combined))
    return out


def bootstrap_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, folds: np.ndarray, groups: np.ndarray,
                   n: int = 500, seed: int = 42) -> dict:
    """Intervalo de 95% para AUC(a) − AUC(b), reamostrando GRUPOS inteiros dentro de cada fold.

    Reamostrar linhas trataria como independentes negócios vizinhos, que não são; o grupo é o
    bloco espacial (ou o mês de abertura, na validação temporal). A estatística é a mesma da
    tabela: média do AUC dos folds.
    """
    rng = np.random.default_rng(seed)
    y, p_a, p_b, groups = np.asarray(y), np.asarray(p_a), np.asarray(p_b), np.asarray(groups)
    per_fold = []
    for k in np.unique(folds):
        rows = np.flatnonzero(folds == k)
        per_fold.append([rows[i] for i in _groups(groups[rows])])
    diffs = []
    for _ in range(n):
        d = []
        for blocks in per_fold:
            pick = rng.integers(0, len(blocks), len(blocks))
            idx = np.concatenate([blocks[i] for i in pick])
            a, b = fast_auc(y[idx], p_a[idx]), fast_auc(y[idx], p_b[idx])
            if not (np.isnan(a) or np.isnan(b)):
                d.append(a - b)
        if d:
            diffs.append(float(np.mean(d)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diferenca": float(np.mean(diffs)), "ic95": [float(lo), float(hi)],
            "prob_maior_que_zero": float(np.mean(np.array(diffs) > 0)), "reamostragens": len(diffs)}


# ------------------------------------------------------------------------------ validação espacial
def cross_validate(train: pd.DataFrame, blocks: pd.Series, node_x: np.ndarray | None = None, adj=None,
                   verbose: bool = True, features: Sequence[str] | None = None) -> dict:
    """Previsões fora da amostra nos mesmos folds espaciais. Sem `node_x`, só o gradient boosting.

    `features` restringe o gradient boosting a uma lista de colunas (padrão: as do modelo em uso).
    """
    y = train[LABEL].to_numpy()
    folds = spatial_folds(blocks)
    oof = {"gbdt": np.zeros(len(train)), "setor": np.zeros(len(train))}
    t, h, s = (train[c].to_numpy() for c in ("mes_estado", "hex_idx", "setor_idx"))
    if node_x is not None:
        oof["gnn"] = np.zeros(len(train))

    for k in range(N_FOLDS):
        te = folds == k
        tr = ~te
        # Referência ingênua: taxa de sobrevivência do setor.
        rate = train.loc[tr].groupby("setor_idx")[LABEL].mean()
        oof["setor"][te] = train.loc[te, "setor_idx"].map(rate).to_numpy()
        oof["gbdt"][te] = gbdt.predict(gbdt.fit(train.loc[tr], features=features), train.loc[te])
        msg = f"  fold {k + 1}/{N_FOLDS}: GBDT AUC {roc_auc_score(y[te], oof['gbdt'][te]):.4f}"

        if node_x is not None:
            # A época de parada da rede é escolhida num fold de treino, nunca no de teste.
            val_mask = folds[tr] == (k + 1) % N_FOLDS
            model = gnn.fit(node_x, adj, t[tr], h[tr], s[tr], y[tr], val_mask)
            oof["gnn"][te] = model.predict(node_x, adj, t[te], h[te], s[te])
            msg += f" | GNN AUC {roc_auc_score(y[te], oof['gnn'][te]):.4f} ({len(model.history)} épocas)"
        if verbose:
            print(msg, flush=True)

    strata = sector_year(train)
    result: dict = {name: metrics(y, p, folds, strata) for name, p in oof.items()}
    result["oof"] = oof
    result["folds"] = folds
    return result


def random_cv_auc(train: pd.DataFrame, seed: int = 42, features: Sequence[str] | None = None) -> float:
    """AUC do GBDT com folds sorteados linha a linha: mostra o quanto a validação ingênua infla."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, N_FOLDS, len(train))
    y = train[LABEL].to_numpy()
    oof = np.zeros(len(train))
    for k in range(N_FOLDS):
        te = folds == k
        oof[te] = gbdt.predict(gbdt.fit(train.loc[~te], features=features), train.loc[te])
    return metrics(y, oof, folds)["auc"]


def single_feature_baselines(train: pd.DataFrame, folds: np.ndarray, columns: Sequence[str],
                             with_sector: bool = False) -> dict[str, dict]:
    """Referências de UMA variável só, nos mesmos folds: o que cada coluna explica sozinha.

    Cada uma é um gradient boosting pequeno sobre a coluna (não monotônico, então capta relações
    em U). Com `with_sector`, o setor entra junto: é a pergunta "quanto esta variável acrescenta
    à taxa do setor?". Um modelo completo que não supere a melhor delas com folga não justifica
    a complexidade.
    """
    y = train[LABEL].to_numpy()
    strata = sector_year(train)
    out = {}
    for col in columns:
        cols = ["setor_idx", col] if with_sector and col != "setor_idx" else [col]
        oof = np.zeros(len(train))
        for k in np.unique(folds):
            te = folds == k
            model = gbdt.fit(train.loc[~te], features=cols, max_iter=80, learning_rate=0.1, max_leaf_nodes=15)
            oof[te] = gbdt.predict(model, train.loc[te])
        m = metrics(y, oof, folds, strata)
        out[col] = {k: m[k] for k in ("auc", "auc_dp", "pr_auc_fechamento", "brier", "auc_setor_ano")}
    return out


# ------------------------------------------------------------------------------ validação temporal
def temporal_splits(mes_estado: np.ndarray, test_years: Sequence[int]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(ano, máscara de treino, máscara de teste) para cada ano de teste.

    Teste: aberturas do ano. Treino: só aberturas cujo desfecho de 24 meses já era conhecido em
    1º de janeiro daquele ano, isto é, abertas até dezembro de três anos antes. As coortes dos
    dois anos intermediários ficam de fora: em produção ainda não teriam rótulo.
    """
    opening = np.asarray(mes_estado) + 1
    year = cohort_year(mes_estado)
    out = []
    for y in test_years:
        january = config.month_to_index(f"{y}-01")
        out.append((int(y), opening <= january - LABEL_LAG_MONTHS, year == y))
    return out


def temporal_validate(train: pd.DataFrame, test_years: Sequence[int], node_x: np.ndarray | None = None, adj=None,
                      features: Sequence[str] | None = None, spatial: np.ndarray | None = None,
                      verbose: bool = True) -> dict:
    """Validação para a frente: cada ano de teste é previsto por um modelo que só conhece o passado.

    Com `spatial` (o fold espacial de cada linha), o teste de cada ano fica restrito a um fold e
    esse fold sai do treino: lugar novo E ano futuro ao mesmo tempo.
    """
    y = train[LABEL].to_numpy()
    t, h, s = (train[c].to_numpy() for c in ("mes_estado", "hex_idx", "setor_idx"))
    year = cohort_year(t)
    pred = {"gbdt": np.full(len(train), np.nan), "setor": np.full(len(train), np.nan)}
    if node_x is not None:
        pred["gnn"] = np.full(len(train), np.nan)
    sizes = {}
    for i, (ano, tr, te) in enumerate(temporal_splits(t, test_years)):
        if spatial is not None:
            held = i % (int(spatial.max()) + 1)
            tr, te = tr & (spatial != held), te & (spatial == held)
        if tr.sum() < MIN_TRAIN_ROWS or te.sum() < MIN_TEST_ROWS or not 0 < y[te].mean() < 1:
            continue
        sizes[ano] = {"treino": int(tr.sum()), "teste": int(te.sum()), "taxa_sobrevivencia": float(y[te].mean())}
        rate = train.loc[tr].groupby("setor_idx")[LABEL].mean()
        pred["setor"][te] = train.loc[te, "setor_idx"].map(rate).fillna(y[tr].mean()).to_numpy()
        pred["gbdt"][te] = gbdt.predict(gbdt.fit(train.loc[tr], features=features), train.loc[te])
        msg = f"  {ano}: treino {tr.sum():,} | teste {te.sum():,} | GBDT AUC {fast_auc(y[te], pred['gbdt'][te]):.4f}"
        if node_x is not None:
            # Parada antecipada na coorte mais recente do treino: também é passado.
            val = year[tr] == year[tr].max()
            model = gnn.fit(node_x, adj, t[tr], h[tr], s[tr], y[tr], val)
            pred["gnn"][te] = model.predict(node_x, adj, t[te], h[te], s[te])
            msg += f" | GNN AUC {fast_auc(y[te], pred['gnn'][te]):.4f}"
        if verbose:
            print(msg, flush=True)

    done = ~np.isnan(pred["gbdt"])
    if not done.any():
        raise ValueError(f"Nenhum dos anos {list(test_years)} tem linhas suficientes para treinar e testar.")
    strata = sector_year(train)
    result: dict = {}
    for name, p in pred.items():
        m = metrics(y[done], p[done], year[done], strata[done])
        m["auc_por_ano"] = {str(a): v for a, v in zip(sorted(sizes), m.pop("auc_por_fold"))}
        m.pop("pr_auc_fechamento_por_fold")
        result[name] = m
    result["anos"] = {str(a): v for a, v in sizes.items()}
    result["pred"] = pred
    result["avaliadas"] = done
    return result
