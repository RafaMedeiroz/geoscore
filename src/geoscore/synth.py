"""Gerador de dados SINTÉTICOS de demonstração para São Paulo.

Nada aqui é dado real. O gerador existe para que o produto rode de ponta a ponta sem baixar
os ~6,6 GB das fontes públicas. Ele grava uma pasta de LANDING com os mesmos arquivos e
layouts que `geoscore.ingest` produz a partir da Receita e do IBGE, de modo que o lakehouse
processa dado sintético e dado real exatamente pelo mesmo caminho:

    cnpj/estabelecimentos/ref=AAAA-MM/   retratos mensais no layout de 30 colunas da Receita
    cnefe/                               endereços com CEP, número, coordenada e setor censitário
    censo/basico/                        população por setor censitário
    contexto/                            renda, empregos e transporte por hexágono (ver abaixo)

Os problemas de qualidade da base real estão embutidos no dado, não em rótulos:

- baixas registradas com atraso, negócios fechados que viram "inaptos" mais de um ano depois
  e outros que nunca saem de "ativa";
- endereços cujo número não existe no cadastro (caem no centroide do CEP), números escritos
  como "1.330" ou "225 A", e CEPs desconhecidos (ficam sem geocodificação);
- um fator local que afeta a sobrevivência e não aparece em nenhuma coluna.

`contexto/` é o único arquivo sem equivalente real hoje: representa fontes complementares
(renda, RAIS, transporte) que o landing real ainda não tem.

O processo gerador é dinâmico: a cada mês a chance de sobreviver depende de quantos
concorrentes estão ativos no entorno naquele mês, então a saturação emerge da simulação.

Os pontos de referência abaixo são centroides aproximados de bairros, usados para dar um
gradiente plausível de renda e de comércio e para nomear os hexágonos no app.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from . import config, grid

# nome, lat, lon, renda per capita (R$/mês), peso de comércio, tem estação
REFERENCE_POINTS = [
    ("Sé", -23.5505, -46.6333, 3200, 10, 1), ("República", -23.5440, -46.6420, 3800, 8, 1),
    ("Avenida Paulista", -23.5614, -46.6559, 9500, 10, 1), ("Jardins", -23.5690, -46.6650, 13500, 6, 0),
    ("Faria Lima", -23.5780, -46.6880, 12500, 10, 1), ("Pinheiros", -23.5670, -46.7020, 9800, 6, 1),
    ("Vila Madalena", -23.5460, -46.6910, 9500, 5, 1), ("Itaim Bibi", -23.5850, -46.6790, 13000, 8, 0),
    ("Vila Olímpia", -23.5950, -46.6860, 11500, 8, 1), ("Berrini", -23.6100, -46.6950, 9500, 8, 1),
    ("Moema", -23.6010, -46.6630, 12000, 5, 1), ("Vila Mariana", -23.5890, -46.6340, 8500, 5, 1),
    ("Perdizes", -23.5370, -46.6780, 9000, 3, 0), ("Higienópolis", -23.5450, -46.6580, 11000, 4, 1),
    ("Morumbi", -23.6010, -46.7200, 9500, 3, 0), ("Brooklin", -23.6200, -46.6850, 9800, 4, 1),
    ("Santo Amaro", -23.6540, -46.7090, 4200, 7, 1), ("Butantã", -23.5710, -46.7200, 5200, 3, 1),
    ("Lapa", -23.5270, -46.7040, 5600, 5, 1), ("Barra Funda", -23.5250, -46.6670, 5500, 5, 1),
    ("Santana", -23.5020, -46.6250, 5200, 5, 1), ("Tucuruvi", -23.4800, -46.6030, 3600, 3, 1),
    ("Casa Verde", -23.5080, -46.6560, 3600, 2, 0), ("Freguesia do Ó", -23.5010, -46.6980, 2900, 2, 0),
    ("Pirituba", -23.4880, -46.7260, 2600, 3, 1), ("Brasilândia", -23.4680, -46.6900, 1500, 1, 0),
    ("Jaçanã", -23.4640, -46.5800, 2100, 1, 0), ("Brás", -23.5450, -46.6160, 2600, 8, 1),
    ("Mooca", -23.5600, -46.5990, 5600, 4, 1), ("Tatuapé", -23.5400, -46.5760, 6200, 6, 1),
    ("Penha", -23.5290, -46.5480, 3000, 4, 1), ("Vila Prudente", -23.5830, -46.5810, 3600, 3, 1),
    ("Ipiranga", -23.5890, -46.6060, 5000, 4, 1), ("Saúde", -23.6180, -46.6390, 7200, 3, 1),
    ("Jabaquara", -23.6460, -46.6410, 4000, 3, 1), ("Sapopemba", -23.6040, -46.5100, 1700, 2, 1),
    ("São Mateus", -23.6120, -46.4770, 1700, 3, 1), ("Itaquera", -23.5420, -46.4710, 1900, 5, 1),
    ("São Miguel Paulista", -23.4930, -46.4440, 1600, 4, 1), ("Guaianases", -23.5420, -46.4150, 1400, 3, 1),
    ("Cidade Tiradentes", -23.5990, -46.4000, 1200, 1, 0), ("Itaim Paulista", -23.5010, -46.3990, 1300, 2, 1),
    ("Ermelino Matarazzo", -23.4900, -46.4800, 1800, 2, 1), ("Campo Limpo", -23.6480, -46.7590, 2300, 3, 1),
    ("Capão Redondo", -23.6680, -46.7800, 1500, 3, 1), ("Jardim Ângela", -23.7100, -46.7700, 1200, 1, 0),
    ("Interlagos", -23.6800, -46.6750, 3800, 3, 1), ("Cidade Ademar", -23.6700, -46.6500, 1800, 2, 0),
    ("Grajaú", -23.7600, -46.6970, 1300, 3, 1), ("Parelheiros", -23.8270, -46.7270, 1100, 1, 0),
    ("Vila Leopoldina", -23.5270, -46.7300, 8500, 3, 1), ("Aclimação", -23.5720, -46.6300, 7500, 2, 0),
    ("Liberdade", -23.5560, -46.6350, 4500, 6, 1), ("Bela Vista", -23.5600, -46.6470, 6000, 6, 0),
    ("Cambuci", -23.5640, -46.6210, 4000, 2, 0), ("Vila Maria", -23.5150, -46.5900, 2900, 3, 0),
    ("Jaguaré", -23.5470, -46.7450, 3600, 2, 1), ("Raposo Tavares", -23.5900, -46.7800, 2400, 1, 0),
    ("Perus", -23.4050, -46.7530, 1500, 1, 1),
]

# Parâmetros do processo gerador por setor.
#   total: aberturas ao longo de todo o histórico      b0: logit-base de sobreviver 24 meses
#   a_*: sensibilidade a população, renda, empregos e transporte
#   c: penalidade por saturação                         inc_e: elasticidade-renda da demanda
#   jw: peso dos empregos na demanda                    rent: penalidade em área de aluguel caro
#   pandemic: probabilidade extra de fechar entre 2020-04 e 2021-03
SECTOR_PARAMS = {
    "farmacia":        dict(total=14500, b0=1.25, a_pop=0.30, a_inc=0.05, a_inc2=0.00, a_jobs=0.12, a_tr=0.10, c=1.00, inc_e=0.2, jw=0.15, rent=0.10, pandemic=0.00),   # noqa: E501
    "restaurante":     dict(total=60000, b0=0.85, a_pop=0.05, a_inc=0.30, a_inc2=0.00, a_jobs=0.40, a_tr=0.12, c=0.90, inc_e=0.6, jw=0.90, rent=0.25, pandemic=0.10),   # noqa: E501
    "cafe_lanchonete": dict(total=66000, b0=0.80, a_pop=0.12, a_inc=0.12, a_inc2=0.00, a_jobs=0.40, a_tr=0.22, c=0.85, inc_e=0.4, jw=1.00, rent=0.22, pandemic=0.08),   # noqa: E501
    "academia":        dict(total=9500,  b0=1.05, a_pop=0.30, a_inc=0.40, a_inc2=0.00, a_jobs=0.10, a_tr=0.06, c=1.10, inc_e=0.7, jw=0.20, rent=0.20, pandemic=0.14),   # noqa: E501
    "pet_shop":        dict(total=14500, b0=1.15, a_pop=0.25, a_inc=0.45, a_inc2=0.00, a_jobs=0.00, a_tr=0.00, c=1.00, inc_e=0.7, jw=0.05, rent=0.15, pandemic=0.00),   # noqa: E501
    "minimercado":     dict(total=35000, b0=1.00, a_pop=0.45, a_inc=-0.15, a_inc2=-0.12, a_jobs=0.00, a_tr=0.05, c=0.95, inc_e=-0.1, jw=0.05, rent=0.12, pandemic=0.00),   # noqa: E501
}

WEIBULL_K = 0.9            # risco decrescente: a mortalidade é maior nos primeiros meses
OWNER_NOISE_SD = 0.55      # qualidade do empreendedor, não observada
LATENT_WEIGHT = 0.40       # peso do fator local não observado
ENTRY_RATIONALITY = 0.35   # quanto as aberturas preferem locais com boa sobrevivência
LOCATION_EFFECT = 1.7      # escala do efeito do local sobre a sobrevivência
# Destino de um negócio que fechou, no registro oficial:
SHARE_BAIXA = 0.88         # dá baixa, com atraso
SHARE_INAPTA = 0.06        # nunca dá baixa e é declarado inapto mais de um ano depois
BAIXA_LAG_DAYS = 90        # atraso médio entre fechar e registrar a baixa
# Qualidade do endereço informado: número que existe no cadastro, número inexistente, CEP desconhecido.
ADDRESS_SHARES = (0.80, 0.16, 0.04)
LANDING_REFS = 3           # quantos retratos mensais gerar (alimentam o histórico SCD2)
DIRECTIONS = ["norte", "nordeste", "leste", "sudeste", "sul", "sudoeste", "oeste", "noroeste"]


def _z(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mu, sd = x[mask].mean(), x[mask].std() + 1e-9
    return np.clip((x - mu) / sd, -3, 3)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _block_noise(cells: list[str], res: int, sigma: float, rng) -> np.ndarray:
    parents = [h3.cell_to_parent(c, res) for c in cells]
    values = {p: rng.normal(0, sigma) for p in sorted(set(parents))}
    return np.array([values[p] for p in parents])


def _describe_location(lat, lon, names, plat, plon) -> tuple[list[str], list[str]]:
    """Nome do ponto de referência mais próximo e uma descrição relativa a ele."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    d = grid.haversine_km(lat[:, None], lon[:, None], plat[None, :], plon[None, :])
    j = d.argmin(axis=1)
    dist = d[np.arange(len(lat)), j]
    bearing = np.degrees(np.arctan2((lon - plon[j]) * np.cos(np.radians(lat)), lat - plat[j])) % 360
    out_name, out_desc = [], []
    for k in range(len(lat)):
        name = names[j[k]]
        out_name.append(name)
        if dist[k] < 0.5:
            out_desc.append(name)
        else:
            direction = DIRECTIONS[int(((bearing[k] + 22.5) % 360) // 45)]
            km = f"{dist[k]:.1f}".replace(".", ",")
            out_desc.append(f"{km} km a {direction} de {name}")
    return out_name, out_desc


def describe_hexes(lat, lon) -> tuple[list[str], list[str]]:
    """Região e descrição ("1,4 km a norte de Pinheiros") de cada ponto, pelos centroides de referência."""
    names = [p[0] for p in REFERENCE_POINTS]
    return _describe_location(lat, lon, names, np.array([p[1] for p in REFERENCE_POINTS]),
                              np.array([p[2] for p in REFERENCE_POINTS]))


def build_hex_context(g: pd.DataFrame, rng) -> tuple[pd.DataFrame, np.ndarray]:
    """Contexto por hexágono (população, renda, empregos, transporte) e o fator latente."""
    cells = g["h3"].tolist()
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    names = [p[0] for p in REFERENCE_POINTS]
    plat = np.array([p[1] for p in REFERENCE_POINTS])
    plon = np.array([p[2] for p in REFERENCE_POINTS])
    pinc = np.array([p[3] for p in REFERENCE_POINTS], dtype=float)
    pcom = np.array([p[4] for p in REFERENCE_POINTS], dtype=float)
    pstation = np.array([p[5] for p in REFERENCE_POINTS], dtype=bool)

    d = grid.haversine_km(lat[:, None], lon[:, None], plat[None, :], plon[None, :])
    d_center = grid.haversine_km(lat, lon, -23.5505, -46.6333)

    # Renda: média dos pontos de referência ponderada por proximidade, com ruído suave.
    w = np.exp(-((d / 2.4) ** 2))
    renda = (w @ pinc + 0.03 * 1500.0) / (w.sum(axis=1) + 0.03)
    renda *= np.exp(_block_noise(cells, 7, 0.12, rng) + rng.normal(0, 0.07, len(cells)))

    # Empregos e fluxo: picos nos polos comerciais.
    comercio = (np.exp(-((d / 1.5) ** 2)) * pcom).sum(axis=1)

    # População: anel residencial denso em volta do centro; represas e serra quase vazias.
    dens = 13000 * np.exp(-((d_center / 17.0) ** 2)) * (1 - 0.55 * np.exp(-((d_center / 2.2) ** 2)))
    dens *= _sigmoid((lat + 23.80) / 0.015) * _sigmoid((-23.43 - lat) / 0.012)
    dens *= np.exp(_block_noise(cells, 7, 0.30, rng) + rng.normal(0, 0.15, len(cells)))
    dens *= 1 / (1 + 0.04 * comercio)
    pop = dens * g["area_km2"].to_numpy()
    pop = np.minimum(pop * (11_450_000 / pop.sum()), 19_000)   # teto de densidade plausível
    pop = np.round(pop * (11_450_000 / pop.sum())).astype(int)

    empregos = comercio * np.exp(rng.normal(0, 0.25, len(cells))) + 0.00008 * pop
    empregos = np.round(empregos * (5_200_000 / empregos.sum())).astype(int)

    dist_estacao = d[:, pstation].min(axis=1)

    # Fator latente (fluxo de rua, segurança, qualidade do entorno): suave no espaço, não observado.
    a2 = grid.ring_matrix(cells, 2)
    raw = _block_noise(cells, 7, 1.0, rng) + rng.normal(0, 0.5, len(cells))
    latent = np.asarray(a2 @ raw).ravel() / np.asarray(a2.sum(axis=1)).ravel()
    latent = (latent - latent.mean()) / latent.std()

    regiao, regiao_desc = _describe_location(lat, lon, names, plat, plon)
    ctx = pd.DataFrame({
        "h3": cells, "lat": lat, "lon": lon, "bloco": g["bloco"],
        "regiao": regiao, "regiao_desc": regiao_desc,
        "populacao": pop, "renda_pc": np.round(renda, 0),
        "empregos": empregos, "dist_estacao_km": np.round(dist_estacao, 3),
    })
    return ctx, latent


def simulate(seed: int = config.SEED) -> dict:
    """Simula aberturas e fechamentos mês a mês e devolve as tabelas no schema da camada silver."""
    rng = np.random.default_rng(seed)
    g = grid.build_grid()
    cells = g["h3"].tolist()
    n = len(cells)
    ctx, latent = build_hex_context(g, rng)
    a1 = grid.ring_matrix(cells, 1)

    pop = ctx["populacao"].to_numpy(float)
    renda = ctx["renda_pc"].to_numpy(float)
    emp = ctx["empregos"].to_numpy(float)
    pop_r1 = np.asarray(a1 @ pop).ravel()
    emp_r1 = np.asarray(a1 @ emp).ravel()
    urban = (pop_r1 + emp_r1) > 3000

    zpop = _z(np.log1p(pop_r1), urban)
    zinc = _z(np.log(renda), urban)
    zjobs = _z(np.log1p(emp_r1), urban)
    ztr = _z(-np.log1p(ctx["dist_estacao_km"].to_numpy()), urban)
    zrent = _z(zinc + zjobs, urban)
    renda_rel = renda / np.median(renda[urban])

    n_months = config.month_to_index(config.SNAPSHOT)
    month_start = (np.datetime64(config.HISTORY_START, "M") + np.arange(n_months + 1)).astype("datetime64[D]")
    snapshot_day = month_start[n_months]
    pan_start = np.datetime64("2020-04-01")
    years = np.arange(n_months) / 12.0
    trend = 1.015 ** years
    month_labels = np.datetime64(config.HISTORY_START, "M") + np.arange(n_months)
    trend[(month_labels >= np.datetime64("2020-04")) & (month_labels <= np.datetime64("2020-12"))] *= 0.70
    trend[(month_labels >= np.datetime64("2021-01")) & (month_labels <= np.datetime64("2022-06"))] *= 1.10
    trend /= trend.mean()

    eta_static, demand, demand_r1, s0 = {}, {}, {}, {}
    for key, p in SECTOR_PARAMS.items():
        eta_static[key] = p["b0"] + LOCATION_EFFECT * (
            p["a_pop"] * zpop + p["a_inc"] * zinc + p["a_inc2"] * (zinc ** 2 - 1)
            + p["a_jobs"] * zjobs + p["a_tr"] * ztr - p["rent"] * np.maximum(zrent, 0)
            + LATENT_WEIGHT * latent
        )
        dem = pop * renda_rel ** p["inc_e"] + p["jw"] * emp
        demand[key] = dem
        demand_r1[key] = np.maximum(np.asarray(a1 @ dem).ravel(), 500.0)
        # Densidade de equilíbrio esperada: cerca de 30% das aberturas seguem ativas.
        s0[key] = 0.30 * p["total"] / (dem.sum() / 1e4)

    s_idx = {k: i for i, k in enumerate(config.SECTOR_KEYS)}
    active = np.zeros((n, config.N_SECTORS))
    close_events = np.zeros((n_months + 1, n, config.N_SECTORS))
    chunks = []

    for m in range(n_months):
        active -= close_events[m]
        comp_r1 = np.asarray(a1 @ active)
        for key, p in SECTOR_PARAMS.items():
            s = s_idx[key]
            ratio = comp_r1[:, s] / (demand_r1[key] / 1e4) / s0[key]
            eta = eta_static[key] - p["c"] * np.log1p(ratio)
            if key == "restaurante":      # polos gastronômicos atraem público
                eta = eta + 0.10 * np.log1p(comp_r1[:, s] / 20.0)
            elif key == "academia":       # cafés por perto ajudam
                eta = eta + 0.10 * np.log1p(comp_r1[:, s_idx["cafe_lanchonete"]] / 10.0)
            elif key == "farmacia":       # compras do dia a dia geram fluxo
                eta = eta + 0.08 * np.log1p(comp_r1[:, s_idx["minimercado"]] / 5.0)

            base = (0.5 * demand[key] + 0.5 * demand_r1[key] / 7.0) ** 0.9
            share = base * np.exp(ENTRY_RATIONALITY * (eta - eta[urban].mean()))
            share[~urban] *= 0.05
            lam = p["total"] / n_months * trend[m] * share / share.sum()
            n_open = rng.poisson(lam)
            k = int(n_open.sum())
            if k == 0:
                continue
            h = np.repeat(np.arange(n), n_open)
            p_local = _sigmoid(eta[h])
            p_true = _sigmoid(eta[h] + rng.normal(0, OWNER_NOISE_SD, k))
            life_months = config.HORIZON_MONTHS * (np.log(rng.uniform(1e-12, 1, k)) / np.log(p_true)) ** (1 / WEIBULL_K)
            open_day = month_start[m] + rng.integers(0, 28, k).astype("timedelta64[D]")
            close_day = open_day + np.minimum(life_months * 30.4375, 40000).astype("timedelta64[D]")
            if p["pandemic"] > 0 and month_start[m] < pan_start:
                hit = (close_day > pan_start) & (rng.uniform(size=k) < p["pandemic"])
                shock = pan_start + rng.integers(0, 365, k).astype("timedelta64[D]")
                close_day = np.where(hit, np.minimum(close_day, shock), close_day)
            cm = (close_day.astype("datetime64[M]") - np.datetime64(config.HISTORY_START, "M")).astype(int)
            cm = np.maximum(cm, m + 1)
            in_window = cm <= n_months
            np.add.at(close_events, (cm[in_window], h[in_window], s), 1.0)
            active[:, s] += n_open
            chunks.append(pd.DataFrame({
                "hex_idx": h, "setor": key, "data_inicio_atividade": open_day,
                "data_fechamento_real": close_day, "p_local_real": p_local,
            }))

    est = pd.concat(chunks, ignore_index=True)
    k = len(est)
    est["cnae_fiscal_principal"] = est["setor"].map({s.key: s.cnae for s in config.SECTORS})
    # Identificador sintético no formato de 14 dígitos; não corresponde a nenhum CNPJ real.
    est["cnpj"] = [f"{i:08d}0001{i % 97:02d}" for i in range(k)]

    # Registro oficial: a baixa chega com atraso, vira "inapta" bem depois, ou nunca chega.
    close = est["data_fechamento_real"].to_numpy()
    fate = rng.uniform(size=k)
    baixa = close + rng.exponential(BAIXA_LAG_DAYS, k).astype("timedelta64[D]")
    inapta = close + (365 + rng.exponential(120, k)).astype("timedelta64[D]")
    nat = np.datetime64("NaT")
    est["data_baixa"] = np.where(fate < SHARE_BAIXA, baixa, nat)
    est["data_inapta"] = np.where((fate >= SHARE_BAIXA) & (fate < SHARE_BAIXA + SHARE_INAPTA), inapta, nat)
    return {"hex_contexto": ctx, "estabelecimentos": est, "snapshot": str(snapshot_day), "seed": seed}


# --------------------------------------------------------------------------- landing sintético
CNEFE_HEADER = [
    "COD_UNICO_ENDERECO", "COD_UF", "COD_MUNICIPIO", "COD_DISTRITO", "COD_SUBDISTRITO", "COD_SETOR", "NUM_QUADRA",
    "NUM_FACE", "CEP", "DSC_LOCALIDADE", "NOM_TIPO_SEGLOGR", "NOM_TITULO_SEGLOGR", "NOM_SEGLOGR", "NUM_ENDERECO",
    "DSC_MODIFICADOR", "NOM_COMP_ELEM1", "VAL_COMP_ELEM1", "NOM_COMP_ELEM2", "VAL_COMP_ELEM2", "NOM_COMP_ELEM3",
    "VAL_COMP_ELEM3", "NOM_COMP_ELEM4", "VAL_COMP_ELEM4", "NOM_COMP_ELEM5", "VAL_COMP_ELEM5", "LATITUDE", "LONGITUDE",
    "NV_GEO_COORD", "COD_ESPECIE", "DSC_ESTABELECIMENTO", "COD_INDICADOR_ESTAB_ENDERECO",
    "COD_INDICADOR_CONST_ENDERECO", "COD_INDICADOR_FINALIDADE_CONST", "COD_TIPO_ESPECI",
]
ESTAB_HEADER = [
    "cnpj_basico", "cnpj_ordem", "cnpj_dv", "identificador_matriz_filial", "nome_fantasia", "situacao_cadastral",
    "data_situacao_cadastral", "motivo_situacao_cadastral", "nome_cidade_exterior", "pais", "data_inicio_atividade",
    "cnae_fiscal_principal", "cnae_fiscal_secundaria", "tipo_logradouro", "logradouro", "numero", "complemento",
    "bairro", "cep", "uf", "municipio", "ddd_1", "telefone_1", "ddd_2", "telefone_2", "ddd_fax", "fax",
    "correio_eletronico", "situacao_especial", "data_situacao_especial",
]


def _write_csv(df: pd.DataFrame, path: Path, header: bool) -> None:
    """Mesmo dialeto do landing real: UTF-8, ";", todos os campos entre aspas, gzip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", header=header, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8",
              compression="gzip", lineterminator="\n")


def _address_fabric(ctx: pd.DataFrame, est_hex: np.ndarray, rng) -> dict:
    """Malha de endereços da cidade sintética: CEPs, endereços com coordenada e setores censitários."""
    n = len(ctx)
    pop = ctx["populacao"].to_numpy()
    emp = ctx["empregos"].to_numpy()
    lat0, lon0 = ctx["lat"].to_numpy(), ctx["lon"].to_numpy()
    has_est = np.bincount(est_hex, minlength=n) > 0
    n_dom = np.where(pop > 0, np.maximum(1, np.round(pop / 30)), 0).astype(int)
    n_nr = np.where((emp > 0) | has_est, np.maximum(1, np.round(emp / 60)), 0).astype(int)
    n_cep = np.where(n_dom + n_nr > 0, np.clip(np.round((pop + emp) / 2500), 1, 12), 0).astype(int)

    # CEPs: código claramente fictício (nenhum CEP real começa com "00").
    cep_hex = np.repeat(np.arange(n), n_cep)
    cep_start = np.concatenate([[0], np.cumsum(n_cep)[:-1]])
    cep_local = np.arange(len(cep_hex)) - cep_start[cep_hex]
    r, theta = 0.30 * np.sqrt(rng.uniform(size=len(cep_hex))), rng.uniform(0, 2 * np.pi, len(cep_hex))
    cep_lat = lat0[cep_hex] + r * np.cos(theta) / 111.2
    cep_lon = lon0[cep_hex] + r * np.sin(theta) / (111.2 * np.cos(np.radians(lat0[cep_hex])))
    cep_code = np.array([f"{100000 + i:08d}" for i in range(len(cep_hex))])

    # Endereços: domicílios (espécie 1) e estabelecimentos de outras finalidades (espécie 6).
    a_hex = np.concatenate([np.repeat(np.arange(n), n_dom), np.repeat(np.arange(n), n_nr)])
    especie = np.concatenate([np.full(n_dom.sum(), "1"), np.full(n_nr.sum(), "6")])
    a_cep = cep_start[a_hex] + (rng.uniform(size=len(a_hex)) * n_cep[a_hex]).astype(int)
    addr = pd.DataFrame({"hex_idx": a_hex, "cep_idx": a_cep, "especie": especie})
    addr = addr.sort_values(["hex_idx", "cep_idx"], kind="stable").reset_index(drop=True)
    addr["numero"] = (addr.groupby("cep_idx").cumcount() + 1) * 7 + 3          # único dentro do CEP
    addr["lat"] = cep_lat[addr["cep_idx"]] + rng.normal(0, 0.03, len(addr)) / 111.2
    addr["lon"] = cep_lon[addr["cep_idx"]] + rng.normal(0, 0.03, len(addr)) / (111.2 * np.cos(np.radians(-23.55)))
    # Dois setores censitários por hexágono (CEPs pares e ímpares), código de 15 dígitos.
    setor_j = cep_local[addr["cep_idx"].to_numpy()] % 2
    addr["cd_setor"] = [f"{config.CITY['ibge']}{h:05d}{j:03d}" for h, j in zip(addr["hex_idx"], setor_j)]

    dom = addr[addr["especie"] == "1"].groupby(["hex_idx", "cd_setor"]).size().rename("dom").reset_index()
    dom["pessoas"] = np.floor(pop[dom["hex_idx"]] * dom["dom"] / n_dom[dom["hex_idx"]]).astype(int)
    alocado = dom.groupby("hex_idx")["pessoas"].transform("sum").to_numpy()
    falta = pd.Series(pop).reindex(dom["hex_idx"]).to_numpy() - alocado
    first = ~dom.duplicated("hex_idx")
    dom.loc[first, "pessoas"] += falta[first.to_numpy()].astype(int)           # a soma por hexágono fecha exata

    hex_addr_count = np.bincount(addr["hex_idx"], minlength=n)
    hex_addr_start = np.concatenate([[0], np.cumsum(hex_addr_count)[:-1]])
    return {"addr": addr, "censo": dom, "cep_code": cep_code,
            "hex_addr_start": hex_addr_start, "hex_addr_count": hex_addr_count}


def write_landing(sim: dict, dest: Path, n_refs: int = LANDING_REFS) -> dict:
    """Grava a cidade simulada como uma pasta de landing no layout das fontes reais."""
    rng = np.random.default_rng(sim["seed"] + 1)
    ctx, est = sim["hex_contexto"], sim["estabelecimentos"]
    dest = Path(dest)
    k = len(est)
    h = est["hex_idx"].to_numpy()
    fab = _address_fabric(ctx, h, rng)
    addr = fab["addr"]

    # --- CNEFE e Censo
    cnefe = pd.DataFrame({c: "" for c in CNEFE_HEADER}, index=range(len(addr)))
    cnefe["COD_UNICO_ENDERECO"] = np.arange(1, len(addr) + 1)
    cnefe["COD_UF"], cnefe["COD_MUNICIPIO"] = "35", config.CITY["ibge"]
    cnefe["COD_SETOR"] = addr["cd_setor"] + "P"
    cnefe["CEP"] = fab["cep_code"][addr["cep_idx"]]
    cnefe["NOM_TIPO_SEGLOGR"], cnefe["NOM_SEGLOGR"] = "RUA", "SINTETICA " + addr["cep_idx"].astype(str)
    cnefe["NUM_ENDERECO"] = addr["numero"]
    cnefe["LATITUDE"], cnefe["LONGITUDE"] = addr["lat"].round(6), addr["lon"].round(6)
    cnefe["NV_GEO_COORD"], cnefe["COD_ESPECIE"] = "1", addr["especie"]
    _write_csv(cnefe, dest / "cnefe" / f"cnefe_{config.CITY['ibge']}.csv.gz", header=True)

    censo = pd.DataFrame({"CD_SETOR": fab["censo"]["cd_setor"], "CD_MUN": config.CITY["ibge"],
                          "NM_MUN": config.CITY["label"], "v0001": fab["censo"]["pessoas"]})
    _write_csv(censo, dest / "censo" / "basico" / f"setores_basico_{config.CITY['ibge']}.csv.gz", header=True)

    # --- Fontes complementares (sem equivalente real por enquanto)
    extra = ctx[["h3", "renda_pc", "empregos", "dist_estacao_km"]]
    _write_csv(extra, dest / "contexto" / "hex_contexto_extra.csv.gz", header=True)

    # --- Endereço informado por cada estabelecimento
    pick = fab["hex_addr_start"][h] + (rng.uniform(size=k) * fab["hex_addr_count"][h]).astype(int)
    cep = fab["cep_code"][addr["cep_idx"].to_numpy()[pick]]
    num = addr["numero"].to_numpy()[pick]
    quality = rng.choice(3, size=k, p=ADDRESS_SHARES)           # 0 exato, 1 número inexistente, 2 CEP desconhecido
    style = rng.uniform(size=k)
    numero = num.astype(str).astype(object)
    numero = np.where((quality == 0) & (style < 0.03) & (num >= 1000),
                      [f"{v // 1000}.{v % 1000:03d}" for v in num], numero)            # "1.330"
    numero = np.where((quality == 0) & (style > 0.98), [f"{v} A" for v in num], numero)   # "225 A"
    numero = np.where((quality == 1) & (style < 0.25), "S/N", numero)
    numero = np.where((quality == 1) & (style >= 0.25), (90000 + rng.integers(0, 9000, k)).astype(str), numero)
    cep = np.where(quality == 2, [f"00999{i % 1000:03d}" for i in range(k)], cep)

    base = pd.DataFrame({c: "" for c in ESTAB_HEADER}, index=range(k))
    base["cnpj_basico"], base["cnpj_ordem"], base["cnpj_dv"] = est["cnpj"].str[:8], "0001", est["cnpj"].str[12:]
    base["identificador_matriz_filial"] = "1"
    base["data_inicio_atividade"] = est["data_inicio_atividade"].dt.strftime("%Y%m%d")
    base["cnae_fiscal_principal"] = est["cnae_fiscal_principal"]
    base["tipo_logradouro"], base["logradouro"] = "RUA", "SINTETICA " + addr["cep_idx"].to_numpy()[pick].astype(str)
    base["numero"], base["cep"] = numero, cep
    base["bairro"] = ctx["regiao"].to_numpy()[h]
    base["uf"], base["municipio"] = "SP", config.CITY["tom_receita"]

    # --- Retratos mensais: a base inteira como estava registrada em cada mês de referência
    last = np.datetime64(config.SNAPSHOT, "M")
    refs = [str(last - i) for i in reversed(range(n_refs))]
    opened = est["data_inicio_atividade"].to_numpy()
    baixa, inapta = est["data_baixa"].to_numpy(), est["data_inapta"].to_numpy()
    counts = {}
    for ref in refs:
        cutoff = np.datetime64(ref + "-01")
        is_baixa = baixa < cutoff                       # NaT compara como falso
        is_inapta = ~is_baixa & (inapta < cutoff)
        snap = base.copy()
        snap["situacao_cadastral"] = np.where(is_baixa, "08", np.where(is_inapta, "04", "02"))
        sit_day = np.where(is_baixa, baixa, np.where(is_inapta, inapta, opened))
        snap["data_situacao_cadastral"] = pd.Series(sit_day).dt.strftime("%Y%m%d")
        snap["motivo_situacao_cadastral"] = np.where(is_baixa, "01", "00")
        snap = snap[opened < cutoff]
        _write_csv(snap, dest / "cnpj" / "estabelecimentos" / f"ref={ref}" / "Estabelecimentos0.csv.gz", header=False)
        counts[ref] = len(snap)

    manifest = {"modo": "sintetico", "seed": sim["seed"], "referencias": counts,
                "enderecos_cnefe": len(cnefe), "setores_censo": len(censo),
                "aviso": "Dados sintéticos de demonstração. Nenhum registro é real."}
    (dest / "_manifest").mkdir(parents=True, exist_ok=True)
    (dest / "_manifest" / "sintetico.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def truth_table(sim: dict) -> pd.DataFrame:
    """Probabilidade real de sobrevivência de cada estabelecimento. Só existe porque o dado é simulado."""
    return sim["estabelecimentos"][["cnpj", "data_fechamento_real", "p_local_real"]].copy()
