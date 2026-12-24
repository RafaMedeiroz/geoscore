"""Grade H3 da cidade e estruturas de vizinhança (anéis e arestas do grafo)."""
from __future__ import annotations

import json

import h3
import numpy as np
import pandas as pd
from scipy import sparse

from . import config


def load_city_geometry() -> dict:
    """Contorno oficial do município (malha do IBGE, GeoJSON)."""
    path = config.REFERENCE_DIR / "sp_municipio_ibge.geojson"
    return json.loads(path.read_text())["features"][0]["geometry"]


def build_grid(res: int = config.H3_RES) -> pd.DataFrame:
    """Um registro por hexágono cujo centro cai dentro do município."""
    cells = sorted(h3.geo_to_cells(load_city_geometry(), res))
    latlng = np.array([h3.cell_to_latlng(c) for c in cells])
    return pd.DataFrame({
        "h3": cells,
        "lat": latlng[:, 0],
        "lon": latlng[:, 1],
        "bloco": [h3.cell_to_parent(c, config.CV_BLOCK_RES) for c in cells],
        "area_km2": [h3.cell_area(c, unit="km^2") for c in cells],
    })


def ring_matrix(cells: list[str], k: int) -> sparse.csr_matrix:
    """Matriz N×N com 1 onde o hexágono j está a até k passos de i (inclui o próprio i)."""
    pos = {c: i for i, c in enumerate(cells)}
    rows, cols = [], []
    for c, i in pos.items():
        for nb in h3.grid_disk(c, k):
            j = pos.get(nb)
            if j is not None:
                rows.append(i)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(cells), len(cells)))


def edge_index(cells: list[str]) -> np.ndarray:
    """Arestas dirigidas (origem, destino) entre hexágonos vizinhos, sem laços."""
    a = ring_matrix(cells, 1).tocoo()
    mask = a.row != a.col
    return np.vstack([a.col[mask], a.row[mask]]).astype(np.int64)


def haversine_km(lat1, lon1, lat2, lon2):
    """Distância em km entre pontos; aceita arrays com broadcasting."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(h))


def hex_polygon(cell: str) -> list[list[float]]:
    """Anel GeoJSON (lon, lat) fechado do hexágono."""
    ring = [[round(lng, 6), round(lat, 6)] for lat, lng in h3.cell_to_boundary(cell)]
    ring.append(ring[0])
    return ring
