"""Baseline tabular: gradient boosting por histogramas.

Usa o HistGradientBoosting do scikit-learn, da mesma família do LightGBM, porque roda em
qualquer máquina sem dependência nativa. Em Databricks a troca por LightGBM ou XGBoost é
direta: a interface usada aqui é só `fit` e `predict_proba`.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features import model_features

PARAMS = {
    "max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 60,
    "l2_regularization": 1.0, "early_stopping": True, "validation_fraction": 0.1,
    "n_iter_no_change": 25, "random_state": 42,
}
CATEGORICAL = ("setor_idx",)


def fit(train: pd.DataFrame, features: Sequence[str] | None = None, **overrides) -> HistGradientBoostingClassifier:
    """Treina sobre `features` (padrão: as features do modelo presentes no frame).

    A lista de colunas fica guardada no modelo, e `predict` lê as mesmas colunas na mesma ordem.
    """
    cols = list(features) if features is not None else model_features(train)
    model = HistGradientBoostingClassifier(**{**PARAMS, "categorical_features": [c in CATEGORICAL for c in cols],
                                              **overrides})
    model.fit(train[cols].to_numpy(dtype=float), train["sobreviveu_24m"].to_numpy())
    model.colunas_ = cols
    return model


def predict(model: HistGradientBoostingClassifier, frame: pd.DataFrame) -> np.ndarray:
    cols = getattr(model, "colunas_", None) or model_features(frame)
    return model.predict_proba(frame[cols].to_numpy(dtype=float))[:, 1]
