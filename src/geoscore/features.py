"""Features point-in-time sobre a grade H3.

A peça central é o painel mensal `ativos[mês, hexágono, setor]`: quantos estabelecimentos
estavam ativos ao fim de cada mês segundo o registro oficial. Toda feature de concorrência
é lida desse painel no mês ANTERIOR à abertura do estabelecimento, de modo que nenhuma
linha de treino enxerga o futuro. O conjunto de escoragem usa a mesma função no último mês
fechado, o que garante que treino e produção calculam as features do mesmo jeito.

No fluxo do produto o painel vem da tabela gold `hex_setor_mes` do lakehouse
(`panel_from_gold`). `build_panel`, que monta o mesmo painel direto dos eventos, existe para
os testes: é a implementação de referência contra a qual o SQL da gold é comparado.

Nem toda fonte existe em todo landing (o real ainda não tem renda, empregos nem transporte).
As features sem dado ficam de fora automaticamente: ver `FeatureStore.features`.

Há dois conjuntos de features. As ADOTADAS (`FEATURES`) são as que o modelo em uso recebe. As
CANDIDATAS (`CANDIDATE_FEATURES`) incluem grupos em avaliação, calculados por fontes extras
(`geoscore.entorno`) e comparados com as adotadas em `geoscore.estudo`, pela mesma validação e
pela mesma margem que decide a troca de modelo. Um grupo só passa a adotado se vencer.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy import sparse

from . import config, grid

WINDOW = 24  # meses das janelas móveis de aberturas e fechamentos

# Features do modelo tabular, na ordem das colunas.
# Perfil dos moradores do ENTORNO pelo Censo (silver.hex_perfil). Só existe com o landing real.
PROFILE_FEATURES = ["pct_0_14", "pct_15_29", "pct_60_mais", "pct_apartamento", "pct_dom_pequeno",
                    "moradores_por_domicilio"]
STATIC_FEATURES = ["populacao", "pop_r1", "renda_pc", "renda_r1", "publico_alvo_pct", "pib_pc", "salario_medio",
                   "empregos_r1", "nao_residenciais_r1", "dist_estacao_km"] + PROFILE_FEATURES
COMPETITION_FEATURES = ["conc_r0", "conc_r1", "conc_r2", "saturacao_r1", "aberturas_24m_r1"]
MIX_FEATURES = [f"ativos_r1_{k}" for k in config.SECTOR_KEYS]
CHURN_FEATURES = ["rotatividade_24m_r2", "ativos_total_r1"]
BASE_FEATURES = ["setor_idx"] + STATIC_FEATURES + COMPETITION_FEATURES + MIX_FEATURES + CHURN_FEATURES

# Comércio do ENTORNO: todas as atividades do CNPJ no anel 1, por segmento (gold.hex_segmento_mes).
# Nenhuma destas usa desfecho de outros negócios; só o que estava aberto no mês anterior.
ENTORNO_FEATURES = [f"com_r1_{k}" for k in config.SEGMENT_KEYS] + [
    "com_total_r1", "com_por_mil_hab_r1", "com_diversidade_r1", "com_idade_media_r1",
    "com_aberturas_24m_r1", "com_rotatividade_24m_r1"]
# Histórico local de mortalidade: parcela das aberturas vizinhas que encerraram antes de 24 meses,
# contando só as que já tinham desfecho conhecido no mês de estado (abertas 25 meses antes ou mais).
HISTORICO_FEATURES = ["hist_falha_24m_com_r1", "hist_falha_24m_setor_r2"]
# Controle de ÉPOCA: o mês de estado, em índice. Não descreve o local: existe para o modelo atribuir
# ao calendário o que é do calendário (crises, mutirões de inaptidão da Receita) em vez de empurrar
# esse efeito para features que crescem com o tempo. Na escoragem é constante: o último mês.
EPOCA_FEATURES = ["epoca"]

CANDIDATE_GROUPS = {"entorno": ENTORNO_FEATURES, "historico": HISTORICO_FEATURES, "epoca": EPOCA_FEATURES}
# Grupos candidatos promovidos a adotados. No estudo de 2026-12 (docs/validacao.md, seção 6) nenhum
# foi recomendado: entorno e histórico ficaram abaixo da margem no AUC espacial, e o controle de
# época, que passa no espacial, não melhora a previsão para a frente no tempo.
ADOPTED_GROUPS: tuple[str, ...] = ()
FEATURES = BASE_FEATURES + [c for g in ADOPTED_GROUPS for c in CANDIDATE_GROUPS[g]]
CANDIDATE_FEATURES = BASE_FEATURES + ENTORNO_FEATURES + HISTORICO_FEATURES + EPOCA_FEATURES

# Grupos usados para explicar o score na interface.
# A coluna `ativos_r1_<setor>` do próprio setor é concorrência, não mix: scoring.group_contributions
# a move de grupo linha a linha.
FEATURE_GROUPS: dict[str, dict[str, Any]] = {
    "concorrencia": {"label": "Concorrência direta", "features": COMPETITION_FEATURES},
    "populacao": {"label": "População do entorno", "features": ["populacao", "pop_r1"]},
    "renda": {"label": "Renda do público",
              "features": ["renda_pc", "renda_r1", "publico_alvo_pct", "pib_pc", "salario_medio"]},
    "empregos": {"label": "Empregos e serviços", "features": ["empregos_r1", "nao_residenciais_r1"]},
    "transporte": {"label": "Acesso a transporte", "features": ["dist_estacao_km"]},
    "perfil": {"label": "Perfil dos moradores", "features": PROFILE_FEATURES},
    "comercio": {"label": "Comércio vizinho", "features": MIX_FEATURES + ["ativos_total_r1"]},
    "rotatividade": {"label": "Rotatividade local", "features": ["rotatividade_24m_r2"]},
    # Só aparecem na explicação quando o grupo candidato é adotado.
    "entorno": {"label": "Comércio do entorno (todas as atividades)", "features": ENTORNO_FEATURES},
    "historico": {"label": "Histórico local de encerramentos", "features": HISTORICO_FEATURES},
}
# Grupos de explicação que dependem de uma FONTE do landing (os candidatos dependem de adoção).
SOURCE_GROUPS = [k for k in FEATURE_GROUPS if k not in CANDIDATE_GROUPS]


class ExtraSource(Protocol):
    """Fonte extra de features: diz quais colunas calcula e as devolve para (mês, hexágono, setor)."""

    features: list[str]

    def columns(self, t: np.ndarray, h: np.ndarray, s: np.ndarray) -> dict[str, np.ndarray]: ...


def model_features(frame: pd.DataFrame) -> list[str]:
    """Features presentes no frame, na ordem canônica."""
    return [c for c in FEATURES if c in frame.columns]


def active_groups(features: list[str]) -> dict:
    """Grupos de explicação restritos às features disponíveis; grupos vazios somem."""
    out = {}
    for key, group in FEATURE_GROUPS.items():
        cols = [c for c in group["features"] if c in features]
        if cols:
            out[key] = {"label": group["label"], "features": cols}
    return out


@dataclass
class Panel:
    """Estado mensal da cidade. Eixos: [mês, hexágono, setor]."""
    cells: list[str]
    ativos: np.ndarray        # ativos ao fim do mês
    cum_aberturas: np.ndarray  # aberturas acumuladas até o fim do mês
    cum_baixas: np.ndarray     # baixas registradas acumuladas até o fim do mês
    a1: sparse.csr_matrix
    a2: sparse.csr_matrix
    static: pd.DataFrame      # contexto por hexágono, na ordem de `cells`

    @property
    def n_months(self) -> int:
        return self.ativos.shape[0]


def _month_idx(dates: pd.Series) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    y0, m0 = (int(x) for x in config.HISTORY_START.split("-"))
    return ((d.year - y0) * 12 + (d.month - m0)).to_numpy()


def _ring(a: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Soma no anel para um tensor [mês, hexágono, ...]."""
    m, n = x.shape[0], x.shape[1]
    flat = np.moveaxis(x, 1, 0).reshape(n, -1)
    out = np.asarray(a @ flat).reshape((n, m) + x.shape[2:])
    return np.moveaxis(out, 0, 1)


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """`x` atrasado em `k` meses no primeiro eixo: a posição t recebe x[t - k]; os k primeiros são zero."""
    return np.concatenate([np.zeros_like(x[:k]), x[:-k]], axis=0)


def window(cum: np.ndarray, months: int = WINDOW) -> np.ndarray:
    """Total dos últimos `months` meses a partir de um acumulado no primeiro eixo."""
    return cum - shift(cum, months)


def encerrada(est: pd.DataFrame) -> np.ndarray:
    """Quem conta como encerrado: a coluna `encerrada`, se existir; senão, situação BAIXADA."""
    if "encerrada" in est.columns:
        return est["encerrada"].to_numpy(dtype=bool)
    return (est["situacao_cadastral"] == "BAIXADA").to_numpy()


def build_panel(est: pd.DataFrame, hex_ctx: pd.DataFrame, n_months: int | None = None,
                perfil: pd.DataFrame | None = None) -> Panel:
    """Painel montado direto dos eventos, em NumPy: a implementação de referência.

    `n_months` é o número de meses fechados (0 .. n_months-1); o padrão é o da cidade sintética.
    """
    cells = hex_ctx["h3"].tolist()
    pos = {c: i for i, c in enumerate(cells)}
    s_pos = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
    if n_months is None:
        n_months = config.month_to_index(config.SNAPSHOT)

    h = est["h3"].map(pos).to_numpy()
    s = est["setor"].map(s_pos).to_numpy()
    shape = (n_months, len(cells), config.N_SECTORS)

    # Eventos anteriores ao início do histórico são acumulados no primeiro mês: um negócio
    # aberto em 1990 e ainda ativo precisa contar como concorrente em todos os meses.
    aberturas = np.zeros(shape, dtype=np.float32)
    m_open = np.maximum(_month_idx(est["data_inicio_atividade"]), 0)
    ok = m_open < n_months
    np.add.at(aberturas, (m_open[ok], h[ok], s[ok]), 1.0)

    baixas = np.zeros(shape, dtype=np.float32)
    closed = encerrada(est)
    m_close = np.maximum(_month_idx(est["data_situacao_cadastral"]), 0)
    ok = closed & (m_close < n_months)
    np.add.at(baixas, (m_close[ok], h[ok], s[ok]), 1.0)

    cum_open, cum_close = aberturas.cumsum(axis=0), baixas.cumsum(axis=0)
    return Panel(
        cells=cells, ativos=cum_open - cum_close, cum_aberturas=cum_open, cum_baixas=cum_close,
        a1=grid.ring_matrix(cells, 1), a2=grid.ring_matrix(cells, 2),
        static=_static_features(hex_ctx, cells, perfil),
    )


def perfil_entorno(perfil: pd.DataFrame, cells: list[str], a1) -> pd.DataFrame:
    """Proporções do Censo no ENTORNO de cada hexágono (ele e os seis vizinhos).

    `perfil` traz contagens por hexágono (silver.hex_perfil). Somam-se as contagens do entorno e só
    então se divide; onde não mora ninguém o resultado é NaN.
    """
    c = perfil.set_index("h3").reindex(cells).fillna(0.0)
    r = {col: np.asarray(a1 @ c[col].to_numpy(float)).ravel() for col in c.columns}
    pessoas = np.where(r["pessoas"] > 0, r["pessoas"], np.nan)
    dom = np.where(r["dom_ocupados"] > 0, r["dom_ocupados"], np.nan)
    return pd.DataFrame({
        "pct_0_14": 100 * r["idade_0_14"] / pessoas,
        "pct_15_29": 100 * r["idade_15_29"] / pessoas,
        "pct_30_59": 100 * r["idade_30_59"] / pessoas,
        "pct_60_mais": 100 * r["idade_60_mais"] / pessoas,
        "pct_apartamento": 100 * r["dom_apartamento"] / dom,
        "pct_condominio": 100 * r["dom_condominio"] / dom,
        "pct_dom_pequeno": 100 * r["dom_1_2_moradores"] / dom,
        "moradores_por_domicilio": r["pessoas"] / dom,
    })


def _static_features(hex_ctx: pd.DataFrame, cells: list[str],
                     perfil: pd.DataFrame | None = None) -> pd.DataFrame:
    """Contexto por hexágono e no entorno (anel 1). Colunas sem nenhuma fonte ficam todas NaN."""
    a1 = grid.ring_matrix(cells, 1)
    n = len(cells)
    censo = perfil_entorno(perfil, cells, a1) if perfil is not None else None

    def do_censo(name: str) -> np.ndarray:
        if censo is None:
            return np.full(n, np.nan)
        v = censo[name].to_numpy(float)       # entorno sem moradores: mediana da grade
        return v if np.isnan(v).all() else np.where(np.isnan(v), np.nanmedian(v), v)

    def col(name: str, contagem: bool = False) -> np.ndarray:
        if name not in hex_ctx.columns:
            return np.full(n, np.nan)
        v = pd.to_numeric(hex_ctx[name], errors="coerce").to_numpy(dtype=float)
        if np.isnan(v).all():
            return v
        # Hexágonos sem nenhum endereço (mata, represa) não têm contexto no lakehouse. Numa CONTAGEM
        # (moradores, endereços, empregos) isso é zero; num indicador (renda, distância) vale a mediana.
        return np.where(np.isnan(v), 0.0 if contagem else np.nanmedian(v), v)

    def ring(v: np.ndarray) -> np.ndarray:
        return np.asarray(a1 @ v).ravel()

    pop = np.nan_to_num(col("populacao", contagem=True))
    pop_r1 = ring(pop)
    renda = col("renda_pc")
    return pd.DataFrame({
        "populacao": pop,
        "pop_r1": pop_r1,
        "renda_pc": renda,
        "renda_r1": np.where(pop_r1 > 0, ring(pop * renda) / np.maximum(pop_r1, 1), renda),
        "publico_alvo_pct": col("publico_alvo_pct"),      # indicadores do município do hexágono
        "pib_pc": col("pib_pc"),
        "salario_medio": col("salario_medio"),
        "empregos_r1": ring(col("empregos", contagem=True)),
        "nao_residenciais_r1": ring(col("enderecos_nao_residenciais", contagem=True)),
        "dist_estacao_km": col("dist_estacao_km"),
        **{name: do_censo(name) for name in PROFILE_FEATURES},
    })


def panel_from_gold(gold: pd.DataFrame, hex_ctx: pd.DataFrame, perfil: pd.DataFrame | None = None) -> Panel:
    """Painel a partir da tabela gold `hex_setor_mes` (colunas h3, setor, mes, aberturas, baixas, conc_r0).

    `hex_ctx` define a grade e a ordem dos hexágonos; linhas da gold fora da grade são ignoradas
    e hexágonos da grade ausentes na gold ficam zerados.
    """
    cells = hex_ctx["h3"].tolist()
    pos = {c: i for i, c in enumerate(cells)}
    s_pos = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
    m_all = _month_idx(pd.to_datetime(gold["mes"]))
    h_all = gold["h3"].map(pos)
    s_all = gold["setor"].map(s_pos)
    ok = h_all.notna().to_numpy() & s_all.notna().to_numpy() & (m_all >= 0)
    m, h, s = m_all[ok], h_all[ok].to_numpy(dtype=int), s_all[ok].to_numpy(dtype=int)
    shape = (int(m.max()) + 1, len(cells), config.N_SECTORS)

    def tensor(column: str) -> np.ndarray:
        out = np.zeros(shape, dtype=np.float32)
        out[m, h, s] = gold[column].to_numpy(dtype=np.float32)[ok]
        return out

    return Panel(
        cells=cells, ativos=tensor("conc_r0"),
        cum_aberturas=tensor("aberturas").cumsum(axis=0), cum_baixas=tensor("baixas").cumsum(axis=0),
        a1=grid.ring_matrix(cells, 1), a2=grid.ring_matrix(cells, 2),
        static=_static_features(hex_ctx, cells, perfil),
    )


class FeatureStore:
    """Tensores derivados do painel, calculados uma vez e consultados por (mês, hexágono, setor).

    `fontes` são fontes extras (ver `geoscore.entorno`). O que elas calculam entra em
    `candidates`; em `features`, só se o grupo estiver em `ADOPTED_GROUPS`.
    """

    def __init__(self, panel: Panel, fontes: Sequence[ExtraSource] = ()):
        self.panel = panel
        self.fontes = list(fontes)
        p = panel
        extras = {c for f in self.fontes for c in f.features}

        def has_source(c: str) -> bool:
            if c in STATIC_FEATURES:
                return bool(p.static[c].notna().any())
            return c in BASE_FEATURES or c in EPOCA_FEATURES or c in extras

        # Só entram no modelo as features cuja fonte existe neste landing.
        self.features = [c for c in FEATURES if has_source(c)]
        self.unavailable = [c for c in FEATURES if c not in self.features]
        self.candidates = [c for c in CANDIDATE_FEATURES if has_source(c)]
        self.conc_r1 = _ring(p.a1, p.ativos)
        self.conc_r2 = _ring(p.a2, p.ativos)

        self.aberturas_24m_r1 = _ring(p.a1, window(p.cum_aberturas))
        # Rotatividade: baixas na janela sobre a base exposta (ativos no início + aberturas no período).
        baixas_w = _ring(p.a2, window(p.cum_baixas).sum(axis=2))
        aberturas_w = _ring(p.a2, window(p.cum_aberturas).sum(axis=2))
        ativos_ini = _ring(p.a2, shift(p.ativos, WINDOW).sum(axis=2))
        base = ativos_ini + aberturas_w
        prior = float(baixas_w.sum() / max(base.sum(), 1.0))
        self.rotatividade_r2 = (baixas_w + 5.0 * prior) / (base + 5.0)   # suavizada onde há poucos dados

    def frame(self, t: np.ndarray, h: np.ndarray, s: np.ndarray, candidates: bool = False) -> pd.DataFrame:
        """Features do estado ao fim do mês `t`, no hexágono `h`, para o setor `s`.

        Com `candidates`, traz também as features candidatas ainda não adotadas.
        """
        p = self.panel
        st = p.static
        out: dict[str, np.ndarray] = {"setor_idx": s.astype(np.int32)}
        for col in STATIC_FEATURES:
            out[col] = st[col].to_numpy()[h]
        out["conc_r0"] = p.ativos[t, h, s]
        out["conc_r1"] = self.conc_r1[t, h, s]
        out["conc_r2"] = self.conc_r2[t, h, s]
        out["saturacao_r1"] = out["conc_r1"] / np.maximum(out["pop_r1"], 500.0) * 1e4
        out["aberturas_24m_r1"] = self.aberturas_24m_r1[t, h, s]
        for k, key in enumerate(config.SECTOR_KEYS):
            out[f"ativos_r1_{key}"] = self.conc_r1[t, h, k]
        out["rotatividade_24m_r2"] = self.rotatividade_r2[t, h]
        out["ativos_total_r1"] = self.conc_r1[t, h].sum(axis=1)
        out["epoca"] = np.asarray(t, dtype=np.int32)
        wanted = self.candidates if candidates else self.features
        for fonte in self.fontes:
            if set(fonte.features) & set(wanted):
                out.update(fonte.columns(t, h, s))
        return pd.DataFrame(out)[wanted]


def training_set_from_gold(treino: pd.DataFrame, store: FeatureStore, candidates: bool = False) -> pd.DataFrame:
    """Linhas e rótulos da tabela gold `treino`, com as features lidas do painel no mês de estado."""
    p = store.panel
    pos = {c: i for i, c in enumerate(p.cells)}
    s_pos = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
    e = treino[treino["h3"].isin(pos)].reset_index(drop=True)
    t = _month_idx(pd.to_datetime(e["mes_estado"]))
    h = e["h3"].map(pos).to_numpy()
    s = e["setor"].map(s_pos).to_numpy()
    x = store.frame(t, h, s, candidates)
    x.insert(0, "cnpj", e["cnpj"].to_numpy())
    x.insert(1, "h3", e["h3"].to_numpy())
    x.insert(2, "setor", e["setor"].to_numpy())
    x.insert(3, "mes_estado", t)
    x.insert(4, "hex_idx", h)
    x["sobreviveu_24m"] = e["sobreviveu_24m"].to_numpy(dtype=np.int8)
    return x


def build_training_set(est: pd.DataFrame, store: FeatureStore, as_of: str | None = None,
                       candidates: bool = False) -> pd.DataFrame:
    """Uma linha por estabelecimento com 24 meses de observação completos.

    Rótulo: 1 se não houve encerramento registrado antes de 24 meses de atividade.
    Features: estado da cidade ao fim do mês anterior à abertura.
    `as_of` (AAAA-MM-DD) é a data de corte; o padrão é o da cidade sintética.
    """
    p = store.panel
    pos = {c: i for i, c in enumerate(p.cells)}
    s_pos = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
    snapshot_day = pd.Timestamp(as_of or config.SNAPSHOT + "-01")
    opened = est["data_inicio_atividade"]
    eligible = (opened >= pd.Timestamp(config.TRAIN_START + "-01")) & \
               (opened + pd.Timedelta(days=config.HORIZON_DAYS) <= snapshot_day)
    e = est.loc[eligible].reset_index(drop=True)

    t = _month_idx(e["data_inicio_atividade"]) - 1
    h = e["h3"].map(pos).to_numpy()
    s = e["setor"].map(s_pos).to_numpy()
    x = store.frame(t, h, s, candidates)

    lifetime = (e["data_situacao_cadastral"] - e["data_inicio_atividade"]).dt.days
    closed_early = encerrada(e) & (lifetime < config.HORIZON_DAYS).to_numpy()
    x.insert(0, "cnpj", e["cnpj"].to_numpy())
    x.insert(1, "h3", e["h3"].to_numpy())
    x.insert(2, "setor", e["setor"].to_numpy())
    x.insert(3, "mes_estado", t)
    x.insert(4, "hex_idx", h)
    x["sobreviveu_24m"] = (~closed_early).astype(np.int8)
    return x


def build_scoring_set(store: FeatureStore, candidates: bool = False) -> pd.DataFrame:
    """Todo par (hexágono, setor) no último mês fechado: o cenário de um novo entrante hoje."""
    p = store.panel
    n = len(p.cells)
    t_last = p.n_months - 1
    h = np.tile(np.arange(n), config.N_SECTORS)
    s = np.repeat(np.arange(config.N_SECTORS), n)
    t = np.full(len(h), t_last)
    x = store.frame(t, h, s, candidates)
    x.insert(0, "h3", np.array(p.cells)[h])
    x.insert(1, "setor", np.array(config.SECTOR_KEYS)[s])
    x.insert(2, "mes_estado", t)
    x.insert(3, "hex_idx", h)
    return x


def node_features(store: FeatureStore) -> tuple[np.ndarray, list[str]]:
    """Features por nó para a rede de grafos: [mês, hexágono, F], apenas informação LOCAL.

    De propósito não há nenhum agregado de anel aqui: aprender o que importa na vizinhança
    é o trabalho das camadas de grafo.
    """
    p = store.panel
    st = p.static
    m = p.n_months
    candidates = {
        "log_pop": ("populacao", lambda v: np.log1p(v)),
        "log_renda": ("renda_pc", lambda v: np.log(np.maximum(v, 1.0))),
        "publico_alvo": ("publico_alvo_pct", lambda v: v / 100.0),
        "log_pib_pc": ("pib_pc", lambda v: np.log(np.maximum(v, 1.0))),
        "log_empregos": ("empregos_r1", lambda v: np.log1p(v / 7.0)),
        "log_nao_residenciais": ("nao_residenciais_r1", lambda v: np.log1p(v / 7.0)),
        "log_dist_estacao": ("dist_estacao_km", lambda v: np.log1p(v)),
        "apartamentos": ("pct_apartamento", lambda v: v / 100.0),
        "idosos": ("pct_60_mais", lambda v: v / 100.0),
        "moradores_por_domicilio": ("moradores_por_domicilio", lambda v: v / 3.0),
    }
    static_names = [name for name, (col, _) in candidates.items() if col in store.features]
    static = np.stack([candidates[name][1](st[candidates[name][0]].to_numpy()) for name in static_names],
                      axis=1)
    dyn = np.concatenate([
        np.log1p(np.maximum(p.ativos, 0)),
        np.log1p(window(p.cum_aberturas)),
        np.log1p(window(p.cum_baixas).sum(axis=2, keepdims=True)),
    ], axis=2)
    x = np.concatenate([np.broadcast_to(static, (m,) + static.shape), dyn], axis=2).astype(np.float32)
    names = (static_names + [f"ativos_{k}" for k in config.SECTOR_KEYS]
             + [f"aberturas24_{k}" for k in config.SECTOR_KEYS] + ["baixas24_total"])
    return x, names
