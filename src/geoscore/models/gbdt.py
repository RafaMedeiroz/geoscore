"""Baseline tabular: gradient boosting por histogramas.

Usa o HistGradientBoosting do scikit-learn, da mesma família do LightGBM, porque roda em
qualquer máquina sem dependência nativa. Em Databricks a troca por LightGBM ou XGBoost é
direta: a interface usada aqui é só `fit` e `predict_proba`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features import model_features

PARAMS = dict(
    max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60,
    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=25, categorical_features=[0], random_state=42,
)


def fit(train: pd.DataFrame, **overrides) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(**{**PARAMS, **overrides})
    model.fit(train[model_features(train)].to_numpy(dtype=float), train["sobreviveu_24m"].to_numpy())
    return model


def predict(model: HistGradientBoostingClassifier, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[model_features(frame)].to_numpy(dtype=float))[:, 1]
