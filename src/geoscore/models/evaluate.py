"""Validação cruzada ESPACIAL e comparação entre os modelos.

Hexágonos vizinhos são parecidos. Se treino e teste forem sorteados linha a linha, o modelo
é avaliado em lugares que praticamente já viu e a métrica sai otimista. Aqui cada fold de
teste é um conjunto de blocos H3 inteiros (~36 km² cada), que nunca aparecem no treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from . import gbdt, gnn

N_FOLDS = 5


def spatial_folds(blocks: pd.Series, n_folds: int = N_FOLDS, seed: int = 42) -> np.ndarray:
    """Número do fold de cada linha; todas as linhas de um bloco ficam no mesmo fold."""
    unique = np.array(sorted(blocks.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    fold_of = {b: i % n_folds for i, b in enumerate(unique)}
    return blocks.map(fold_of).to_numpy()


def metrics(y: np.ndarray, p: np.ndarray, folds: np.ndarray) -> dict:
    """AUC e PR-AUC são a média dos folds; Brier e log loss são calculados sobre todas as linhas.

    A média por fold é a leitura honesta do AUC. Juntar as previsões de todos os folds em um
    único AUC mistura dois efeitos: ordenar bem dentro de uma região e acertar o nível entre
    regiões, e este último varia de fold para fold de um jeito que distorce a comparação.
    """
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ks = np.unique(folds)
    auc = [float(roc_auc_score(y[folds == k], p[folds == k])) for k in ks]
    pr = [float(average_precision_score(y[folds == k], p[folds == k])) for k in ks]
    return {
        "auc": float(np.mean(auc)),
        "pr_auc": float(np.mean(pr)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p)),
        "auc_por_fold": auc,
    }


def cross_validate(train: pd.DataFrame, blocks: pd.Series, node_x: np.ndarray | None = None, adj=None,
                   verbose: bool = True) -> dict:
    """Previsões fora da amostra nos mesmos folds espaciais. Sem `node_x`, só o gradient boosting."""
    y = train["sobreviveu_24m"].to_numpy()
    folds = spatial_folds(blocks)
    with_gnn = node_x is not None
    oof = {"gbdt": np.zeros(len(train)), "setor": np.zeros(len(train))}
    if with_gnn:
        oof["gnn"] = np.zeros(len(train))
    t, h, s = (train[c].to_numpy() for c in ("mes_estado", "hex_idx", "setor_idx"))

    for k in range(N_FOLDS):
        te = folds == k
        tr = ~te
        # Referência ingênua: taxa de sobrevivência do setor.
        rate = train.loc[tr].groupby("setor_idx")["sobreviveu_24m"].mean()
        oof["setor"][te] = train.loc[te, "setor_idx"].map(rate).to_numpy()

        oof["gbdt"][te] = gbdt.predict(gbdt.fit(train.loc[tr]), train.loc[te])

        if not with_gnn:
            if verbose:
                print(f"  fold {k + 1}/{N_FOLDS}: GBDT AUC {roc_auc_score(y[te], oof['gbdt'][te]):.4f}")
            continue
        # A época de parada da rede é escolhida num fold de treino, nunca no de teste.
        val_mask = folds[tr] == (k + 1) % N_FOLDS
        model = gnn.fit(node_x, adj, t[tr], h[tr], s[tr], y[tr], val_mask)
        oof["gnn"][te] = model.predict(node_x, adj, t[te], h[te], s[te])
        if verbose:
            print(f"  fold {k + 1}/{N_FOLDS}: GBDT AUC {roc_auc_score(y[te], oof['gbdt'][te]):.4f} | "
                  f"GNN AUC {roc_auc_score(y[te], oof['gnn'][te]):.4f} ({len(model.history)} épocas)")

    result = {name: metrics(y, p, folds) for name, p in oof.items()}
    result["oof"] = oof
    result["folds"] = folds
    return result


def random_cv_auc(train: pd.DataFrame, seed: int = 42) -> float:
    """AUC do GBDT com folds sorteados linha a linha: mostra o quanto a validação ingênua infla."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, N_FOLDS, len(train))
    y = train["sobreviveu_24m"].to_numpy()
    oof = np.zeros(len(train))
    for k in range(N_FOLDS):
        te = folds == k
        oof[te] = gbdt.predict(gbdt.fit(train.loc[~te]), train.loc[te])
    return metrics(y, oof, folds)["auc"]
