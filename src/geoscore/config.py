"""Configuração central do GeoScore: perfis, caminhos, grade espacial, janelas de tempo e setores.

Um PERFIL descreve um estudo: onde (um município ou um estado), o quê (os setores, cada um
um CNAE) e com que parâmetros. O perfil ativo vem da variável de ambiente GEOSCORE_PROFILE;
sem ela vale o `demo`, a cidade de São Paulo com seis setores de comércio e serviços.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"


@dataclass(frozen=True)
class Sector:
    key: str
    label: str
    cnae: str
    cnae_desc: str


@dataclass(frozen=True)
class Profile:
    key: str
    produto: str                    # título mostrado no app
    label: str                      # nome do recorte geográfico
    sectors: tuple[Sector, ...]
    uf: str = "SP"                  # sigla da UF na Receita
    cod_uf: str = "35"              # código IBGE da UF
    municipio_tom: str | None = None    # código do município na Receita; None = estado inteiro
    municipio_ibge: str | None = None
    center: tuple[float, float] = (-46.6333, -23.5505)
    zoom: float = 10.3
    history_start: str = "2000-01"  # início do painel mensal
    train_start: str = "2012-01"    # 24 meses de histórico antes da primeira linha de treino
    min_pop_grade: int = 0          # hexágonos com menos moradores ficam fora do painel (escala estadual)
    min_pop_r1: int = 5000          # elegibilidade: moradores no entorno
    min_jobs_r1: int = 5000         # ou empregos no entorno, quando a fonte existe
    use_gnn: bool = True            # a rede de grafos é full-batch: só cabe na escala de uma cidade


_DEMO_SECTORS = (
    Sector("farmacia", "Farmácia", "4771701",
           "Comércio varejista de produtos farmacêuticos, sem manipulação de fórmulas"),
    Sector("restaurante", "Restaurante", "5611201", "Restaurantes e similares"),
    Sector("cafe_lanchonete", "Café e lanchonete", "5611203",
           "Lanchonetes, casas de chá, de sucos e similares"),
    Sector("academia", "Academia", "9313100", "Atividades de condicionamento físico"),
    Sector("pet_shop", "Pet shop", "4789004",
           "Comércio varejista de animais vivos e de artigos e alimentos para animais de estimação"),
    Sector("minimercado", "Minimercado", "4712100",
           "Comércio varejista de mercadorias em geral, com predominância de produtos alimentícios "
           "- minimercados, mercearias e armazéns"),
)
PROFILES = {
    "demo": Profile(
        key="demo", produto="GeoScore", label="São Paulo", sectors=_DEMO_SECTORS,
        municipio_tom="7107", municipio_ibge="3550308",
    ),
}
PROFILE = PROFILES[os.environ.get("GEOSCORE_PROFILE", "demo")]

# O app lê por padrão os artefatos do dado real; a cidade sintética fica em uma pasta à parte.
SERVING_DIR = ROOT / "app" / "data"
SERVING_DIR_SINTETICO = ROOT / "app" / "data_sintetico"

# --- Grade espacial -------------------------------------------------------
H3_RES = 8          # ~0,74 km² por hexágono: escala de "entorno a pé"
CV_BLOCK_RES = 6    # ~36 km² por bloco: unidade da validação cruzada espacial

# --- Janelas de tempo (meses no formato AAAA-MM) --------------------------
HISTORY_START = PROFILE.history_start
TRAIN_START = PROFILE.train_start
SNAPSHOT = "2026-11"        # só para a cidade sintética; com dado real vem do último retrato carregado
HORIZON_MONTHS = 24         # horizonte do rótulo de sobrevivência
HORIZON_DAYS = 730

CITY = {
    "key": PROFILE.key,
    "label": PROFILE.label,
    "ibge": PROFILE.municipio_ibge,
    "tom_receita": PROFILE.municipio_tom,   # código de município usado na base de CNPJ da Receita
    "center": list(PROFILE.center),
    "zoom": PROFILE.zoom,
}

SECTORS: tuple[Sector, ...] = PROFILE.sectors
SECTOR_KEYS = [s.key for s in SECTORS]
N_SECTORS = len(SECTORS)

# Segmentos do comércio do entorno (todas as atividades do CNPJ, não só os setores do estudo).
# A regra CNAE -> segmento mora em lakehouse/transforms.py (SEGMENTOS); um teste confere a sincronia.
SEGMENT_KEYS = ["varejo_alimentar", "varejo_outros", "atacado_veiculos", "alimentacao", "saude", "educacao",
                "beleza_pessoais", "lazer_esporte", "escritorios", "industria", "construcao", "transporte", "outros"]

# --- Regras de produto ----------------------------------------------------
MIN_POP_R1 = PROFILE.min_pop_r1
MIN_JOBS_R1 = PROFILE.min_jobs_r1
OPP_WEIGHT_SURVIVAL = 0.6
OPP_WEIGHT_WHITESPACE = 0.4

SEED = 42


def month_to_index(month: str, start: str = HISTORY_START) -> int:
    """Converte 'AAAA-MM' em número de meses desde o início do histórico."""
    y, m = (int(x) for x in month.split("-"))
    y0, m0 = (int(x) for x in start.split("-"))
    return (y - y0) * 12 + (m - m0)


def index_to_month(idx: int, start: str = HISTORY_START) -> str:
    y0, m0 = (int(x) for x in start.split("-"))
    total = y0 * 12 + (m0 - 1) + idx
    return f"{total // 12:04d}-{total % 12 + 1:02d}"
