"""Features candidatas do ENTORNO: o comércio de todas as atividades e o histórico local.

O modelo de base só enxerga os setores do estudo. Estas duas fontes extras descrevem o resto
da vizinhança, sempre no mês ANTERIOR à abertura avaliada:

- `ComercioSource` lê a gold `hex_segmento_mes` (todo o CNPJ do recorte, por segmento) e calcula
  composição, densidade, diversidade, idade média e rotatividade do comércio no anel 1;
- `HistoricoSource` mede a mortalidade passada do lugar: das aberturas vizinhas que já tinham o
  desfecho de 24 meses conhecido, quantas encerraram antes do prazo.

As duas implementam `features.ExtraSource` e entram no `FeatureStore` como candidatas. Se viram
features do modelo em uso é decidido em `geoscore.estudo`, não aqui.

Cuidado point-in-time do histórico: o desfecho de uma abertura só é conhecido 24 meses depois.
Ler antes disso seria usar o futuro, então tudo que depende de desfecho é atrasado em
`OUTCOME_LAG` meses. Isso vale para vizinhos; o desfecho do próprio negócio avaliado nunca
entra, porque ele ainda não abriu no mês de estado.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .features import ENTORNO_FEATURES, HISTORICO_FEATURES, WINDOW, Panel, _month_idx, _ring, encerrada, shift, window

OUTCOME_LAG = 25        # meses até o desfecho de 24 meses de uma abertura ser conhecido com folga
HIST_WINDOW = 60        # o histórico de mortalidade olha as aberturas dos 5 anos anteriores ao atraso
SMOOTH_COMERCIO = 20.0  # pseudo-observações que puxam as taxas para a média da cidade no mesmo mês
SMOOTH_SETOR = 10.0


@dataclass
class Comercio:
    """Painel mensal do comércio geral. Eixos: [mês, hexágono, segmento] ou [mês, hexágono]."""
    ativos: np.ndarray            # ativos ao fim do mês, por segmento
    cum_aberturas: np.ndarray     # aberturas acumuladas, todos os segmentos
    cum_baixas: np.ndarray        # encerramentos acumulados, todos os segmentos
    soma_nascimento: np.ndarray   # soma do mês de nascimento (índice) de quem está ativo
    cum_falhas: np.ndarray        # aberturas acumuladas que encerraram antes de 24 meses (pelo mês de abertura)


def comercio_from_gold(gold: pd.DataFrame, cells: list[str], n_months: int) -> Comercio:
    """Tensores a partir da gold esparsa `hex_segmento_mes`. Linhas fora da grade são ignoradas."""
    pos = {c: i for i, c in enumerate(cells)}
    g_pos = {k: i for i, k in enumerate(config.SEGMENT_KEYS)}
    m_all = _month_idx(pd.to_datetime(gold["mes"]))
    h_all, g_all = gold["h3"].map(pos), gold["segmento"].map(g_pos)
    ok = h_all.notna().to_numpy() & g_all.notna().to_numpy() & (m_all >= 0) & (m_all < n_months)
    m, h, g = m_all[ok], h_all[ok].to_numpy(dtype=int), g_all[ok].to_numpy(dtype=int)

    def by_segment(column: str) -> np.ndarray:
        out = np.zeros((n_months, len(cells), len(g_pos)), dtype=np.float32)
        np.add.at(out, (m, h, g), gold[column].to_numpy(dtype=np.float32)[ok])
        return out

    def total(column: str) -> np.ndarray:
        out = np.zeros((n_months, len(cells)), dtype=np.float64)
        np.add.at(out, (m, h), gold[column].to_numpy(dtype=np.float64)[ok])
        return out

    aberturas, baixas = by_segment("aberturas"), by_segment("baixas")
    return Comercio(
        ativos=(aberturas - baixas).cumsum(axis=0),
        cum_aberturas=aberturas.sum(axis=2).cumsum(axis=0),
        cum_baixas=baixas.sum(axis=2).cumsum(axis=0),
        soma_nascimento=(total("nascimento_aberturas") - total("nascimento_baixas")).cumsum(axis=0),
        cum_falhas=total("aberturas_falharam_24m").cumsum(axis=0),
    )


def ring_rate(a, events: np.ndarray, base: np.ndarray, k: float) -> np.ndarray:
    """events / base somados no anel `a`, puxada para a taxa da cidade NO MESMO MÊS onde a base é pequena.

    `events` e `base` são [mês, hexágono, ...]. A taxa da cidade usada na suavização é a de cada
    mês (soma no eixo dos hexágonos), não a do histórico inteiro: uma média global carregaria
    informação de meses futuros para dentro da feature.
    """
    prior = events.sum(axis=1, keepdims=True) / np.maximum(base.sum(axis=1, keepdims=True), 1.0)
    return (_ring(a, events) + k * prior) / (_ring(a, base) + k)


def past_failure_rate(a, cum_falhas: np.ndarray, cum_aberturas: np.ndarray, k: float) -> np.ndarray:
    """Parcela das aberturas do anel com desfecho JÁ CONHECIDO que encerraram antes de 24 meses.

    No mês t entram as aberturas de (t − OUTCOME_LAG − HIST_WINDOW, t − OUTCOME_LAG].
    """
    falhas = window(shift(cum_falhas, OUTCOME_LAG), HIST_WINDOW)
    aberturas = window(shift(cum_aberturas, OUTCOME_LAG), HIST_WINDOW)
    return ring_rate(a, falhas, aberturas, k)


class ComercioSource:
    """Composição, densidade, idade e rotatividade do comércio de todas as atividades no anel 1."""

    def __init__(self, panel: Panel, com: Comercio):
        if com.ativos.shape[:2] != panel.ativos.shape[:2]:
            raise ValueError("O painel do comércio geral precisa ter os mesmos meses e hexágonos do painel.")
        self.features = [*ENTORNO_FEATURES, HISTORICO_FEATURES[0]]
        a1 = panel.a1
        self.pop_r1 = panel.static["pop_r1"].to_numpy()
        self.ativos_r1 = _ring(a1, np.maximum(com.ativos, 0))
        self.total_r1 = self.ativos_r1.sum(axis=2)
        share = self.ativos_r1 / np.maximum(self.total_r1, 1.0)[..., None]
        self.diversidade_r1 = -(share * np.log(np.where(share > 0, share, 1.0))).sum(axis=2)   # entropia de Shannon

        month = np.arange(com.ativos.shape[0], dtype=np.float64)[:, None]
        nascimento_r1 = _ring(a1, com.soma_nascimento)
        self.idade_media_r1 = np.maximum(month * self.total_r1 - nascimento_r1, 0) / np.maximum(self.total_r1, 1.0) / 12

        aberturas_w = window(com.cum_aberturas)
        ativos_ini = shift(np.maximum(com.ativos, 0).sum(axis=2), WINDOW)
        self.aberturas_24m_r1 = _ring(a1, aberturas_w)
        # Rotatividade: encerramentos na janela sobre a base exposta (ativos no início + aberturas).
        self.rotatividade_r1 = ring_rate(a1, window(com.cum_baixas), ativos_ini + aberturas_w, SMOOTH_COMERCIO)
        self.hist_falha_r1 = past_failure_rate(a1, com.cum_falhas, com.cum_aberturas, SMOOTH_COMERCIO)

    def columns(self, t: np.ndarray, h: np.ndarray, s: np.ndarray) -> dict[str, np.ndarray]:
        out = {f"com_r1_{key}": self.ativos_r1[t, h, g] for g, key in enumerate(config.SEGMENT_KEYS)}
        total = self.total_r1[t, h]
        out["com_total_r1"] = total
        out["com_por_mil_hab_r1"] = total / np.maximum(self.pop_r1[h], 500.0) * 1e3
        out["com_diversidade_r1"] = self.diversidade_r1[t, h]
        out["com_idade_media_r1"] = self.idade_media_r1[t, h]
        out["com_aberturas_24m_r1"] = self.aberturas_24m_r1[t, h]
        out["com_rotatividade_24m_r1"] = self.rotatividade_r1[t, h]
        out["hist_falha_24m_com_r1"] = self.hist_falha_r1[t, h]
        return out


class HistoricoSource:
    """Mortalidade passada do MESMO SETOR no anel 2, a partir dos estabelecimentos do estudo.

    `est` traz uma linha por estabelecimento (h3, setor, data_inicio_atividade,
    data_situacao_cadastral e `encerrada` ou `situacao_cadastral`).
    """

    def __init__(self, panel: Panel, est: pd.DataFrame):
        self.features = [HISTORICO_FEATURES[1]]
        pos = {c: i for i, c in enumerate(panel.cells)}
        s_pos = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
        e = est[est["h3"].isin(pos) & est["setor"].isin(s_pos)]
        n_months = panel.n_months
        m = np.maximum(_month_idx(e["data_inicio_atividade"]), 0)
        h, s = e["h3"].map(pos).to_numpy(), e["setor"].map(s_pos).to_numpy()
        lifetime = (e["data_situacao_cadastral"] - e["data_inicio_atividade"]).dt.days.to_numpy()
        failed = encerrada(e) & (lifetime < config.HORIZON_DAYS)
        ok = m < n_months
        shape = (n_months, len(panel.cells), config.N_SECTORS)
        aberturas, falhas = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        np.add.at(aberturas, (m[ok], h[ok], s[ok]), 1.0)
        np.add.at(falhas, (m[ok & failed], h[ok & failed], s[ok & failed]), 1.0)
        self.hist_falha_r2 = past_failure_rate(panel.a2, falhas.cumsum(axis=0), aberturas.cumsum(axis=0),
                                               SMOOTH_SETOR)

    def columns(self, t: np.ndarray, h: np.ndarray, s: np.ndarray) -> dict[str, np.ndarray]:
        return {"hist_falha_24m_setor_r2": self.hist_falha_r2[t, h, s]}
