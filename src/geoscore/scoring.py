"""Do modelo ao produto: scores por hexágono, índice de oportunidade e explicação."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import FeatureStore, active_groups, model_features
from .models import gbdt

CHALLENGER_MARGIN = 0.005   # ganho mínimo de AUC para a rede de grafos substituir o baseline


def pick_champion(cv: dict) -> str:
    """O baseline tabular é mais barato e explicável; a rede só assume se ganhar com folga."""
    if "gnn" not in cv:
        return "gbdt"
    return "gnn" if cv["gnn"]["auc"] - cv["gbdt"]["auc"] > CHALLENGER_MARGIN else "gbdt"


def _pct_rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True, method="average")


def build_scores(scoring: pd.DataFrame, p_gbdt: np.ndarray, p_gnn: np.ndarray | None, champion: str) -> pd.DataFrame:
    """Probabilidade de sobrevivência, saturação e índice de oportunidade por (hexágono, setor).

    nota = 0,6 × percentil da sobrevivência + 0,4 × (1 − percentil da saturação)
    oportunidade = percentil da nota × 100

    Tudo é calculado dentro do setor, apenas entre hexágonos elegíveis (entorno com moradores
    ou empregos suficientes para sustentar um negócio). O índice final é um percentil para que
    a escala seja lida direto: 90 significa "melhor que 90% das áreas elegíveis da cidade".
    """
    df = scoring[["h3", "setor", "hex_idx", "pop_r1", "conc_r0", "conc_r1", "conc_r2",
                  "saturacao_r1", "aberturas_24m_r1", "rotatividade_24m_r2"]].copy()
    df["p_gbdt"] = p_gbdt
    df["p_gnn"] = np.nan if p_gnn is None else p_gnn
    df["p"] = df[f"p_{champion}"]
    df["elegivel"] = df["pop_r1"] >= config.MIN_POP_R1
    if "empregos_r1" in scoring.columns:        # polos de emprego com pouca moradia também contam
        df["elegivel"] |= scoring["empregos_r1"] >= config.MIN_JOBS_R1

    el = df[df["elegivel"]]
    surv_rank = el.groupby("setor")["p"].transform(_pct_rank)
    sat_rank = el.groupby("setor")["saturacao_r1"].transform(_pct_rank)
    nota = config.OPP_WEIGHT_SURVIVAL * surv_rank + config.OPP_WEIGHT_WHITESPACE * (1 - sat_rank)
    opp = 100 * nota.groupby(el["setor"]).transform(_pct_rank)
    df["oportunidade"] = opp.reindex(df.index)
    df["posicao"] = df.groupby("setor")["oportunidade"].rank(ascending=False, method="first")
    return df


def group_contributions(model, scoring: pd.DataFrame, eligible: np.ndarray) -> pd.DataFrame:
    """Contribuição de cada grupo de features, em pontos percentuais de sobrevivência.

    Para cada grupo, troca os valores do hexágono pela mediana do setor (entre elegíveis) e
    mede quanto a previsão muda. Lê-se: "se a concorrência daqui fosse a típica da cidade,
    o score seria X pontos maior ou menor". É uma explicação por contraste, não um valor de
    Shapley: os grupos não somam exatamente a diferença para a média.
    """
    base = gbdt.predict(model, scoring)
    medians = scoring.loc[eligible].groupby("setor").median(numeric_only=True)
    typical = {col: scoring["setor"].map(medians[col]).to_numpy() for col in medians.columns}
    own_col = "ativos_r1_" + scoring["setor"]          # contagem do próprio setor: é concorrência
    out = {}
    for key, group in active_groups(model_features(scoring)).items():
        ablated = scoring.copy()
        for col in group["features"]:
            is_own = (own_col == col).to_numpy()
            if key == "comercio":                      # não mexe na coluna do próprio setor
                ablated[col] = np.where(is_own, scoring[col], typical[col])
            else:
                ablated[col] = typical[col]
        if key == "concorrencia":
            for col in sorted(set(own_col)):
                is_own = (own_col == col).to_numpy()
                ablated[col] = np.where(is_own, typical[col], ablated[col])
            # o total de ativos acompanha a troca da contagem do próprio setor
            own_now = np.select([(own_col == c).to_numpy() for c in sorted(set(own_col))],
                                [scoring[c].to_numpy() for c in sorted(set(own_col))])
            own_typ = np.select([(own_col == c).to_numpy() for c in sorted(set(own_col))],
                                [typical[c] for c in sorted(set(own_col))])
            ablated["ativos_total_r1"] = scoring["ativos_total_r1"] - own_now + own_typ
        out[key] = (base - gbdt.predict(model, ablated)) * 100
    return pd.DataFrame(out, index=scoring.index)


def competitor_series(store: FeatureStore) -> tuple[list[str], np.ndarray]:
    """Concorrentes ativos no anel 1 em cada dezembro, mais o último mês fechado."""
    n_months = store.panel.n_months
    first = config.month_to_index("2014-12")
    idx = list(range(first, n_months, 12))
    labels = [config.index_to_month(i)[:4] for i in idx]
    if idx[-1] != n_months - 1:
        idx.append(n_months - 1)
        labels.append(config.index_to_month(n_months - 1)[:4])
    return labels, store.conc_r1[idx]     # [pontos, hexágono, setor]
