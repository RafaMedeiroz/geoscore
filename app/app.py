"""GeoScore: API e interface.

O app é autocontido: depende apenas do contrato de arquivos em `app/data/`, gerado por
`python -m geoscore.pipeline` (local) ou pelo job de escoragem (Databricks).

    uvicorn app:app --app-dir app --port 8000      # local
    python app.py                                  # Databricks Apps (porta em DATABRICKS_APP_PORT)
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
FILES = ("meta.json", "hexes.json", "grid.geojson", "scores.json", "details.json")


def _resolve_data_dir() -> Path:
    """Pasta local por padrão; em Databricks, baixa os artefatos de um Volume do Unity Catalog.

    O caminho do Volume ainda não foi exercitado em um workspace real.
    """
    volume = os.environ.get("GEOSCORE_VOLUME_PATH")
    if not volume:
        return Path(os.environ.get("GEOSCORE_DATA_DIR", HERE / "data"))
    from databricks.sdk import WorkspaceClient  # disponível no runtime do Databricks Apps

    client = WorkspaceClient()
    target = Path(tempfile.mkdtemp(prefix="geoscore_"))
    for name in FILES:
        with client.files.download(f"{volume.rstrip('/')}/{name}").contents as src:
            (target / name).write_bytes(src.read())
    return target


class Store:
    """Artefatos de serving em memória. Na escala de uma cidade são poucos megabytes."""

    def __init__(self, data_dir: Path):
        missing = [f for f in FILES if not (data_dir / f).exists()]
        if missing:
            raise RuntimeError(
                f"Artefatos ausentes em {data_dir}: {missing}. Rode `python -m geoscore.pipeline`.")
        self.meta = json.loads((data_dir / "meta.json").read_text())
        self.hexes = json.loads((data_dir / "hexes.json").read_text())
        self.grid = (data_dir / "grid.geojson").read_bytes()
        self.scores = json.loads((data_dir / "scores.json").read_text())
        self.details = json.loads((data_dir / "details.json").read_text())
        self.index = {h["h3"]: i for i, h in enumerate(self.hexes)}
        self.sectors = {s["key"]: s for s in self.meta["setores"]}

    def sector(self, key: str) -> dict:
        if key not in self.sectors:
            raise HTTPException(404, f"Setor desconhecido: {key}")
        return self.sectors[key]

    def hex_summary(self, i: int, sector: str) -> dict:
        sc = self.scores[sector]
        h = self.hexes[i]
        return {
            "h3": h["h3"], "i": i, "regiao": h["regiao"], "local": h["local"],
            "lat": h["lat"], "lon": h["lon"],
            "oportunidade": sc["oportunidade"][i], "sobrevivencia": sc["sobrevivencia"][i],
            "saturacao": sc["saturacao"][i], "concorrentes": sc["concorrentes"][i],
            "posicao": sc["posicao"][i],
        }


store = Store(_resolve_data_dir())
app = FastAPI(title="GeoScore API", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "referencia": store.meta["dados"]["referencia"]}


@app.get("/api/meta")
def meta() -> dict:
    """Setores, métricas dos modelos, regras do índice e aviso sobre a origem dos dados."""
    return store.meta


@app.get("/api/grid")
def grid() -> Response:
    """Geometria dos hexágonos H3 (GeoJSON). O `id` de cada feição é a posição nos vetores de score."""
    return Response(store.grid, media_type="application/geo+json")


@app.get("/api/hexes")
def hexes() -> list:
    """Contexto estático de cada hexágono, na mesma ordem da grade."""
    return store.hexes


@app.get("/api/scores/{sector}")
def scores(sector: str) -> dict:
    """Vetores de score do setor, alinhados à ordem da grade."""
    store.sector(sector)
    return store.scores[sector]


@app.get("/api/ranking/{sector}")
def ranking(sector: str, limit: int = Query(10, ge=1, le=200)) -> list:
    """Melhores hexágonos do setor pelo índice de oportunidade."""
    store.sector(sector)
    pos = store.scores[sector]["posicao"]
    order = sorted((p, i) for i, p in enumerate(pos) if p is not None)[:limit]
    return [store.hex_summary(i, sector) for _, i in order]


@app.get("/api/hex/{h3}")
def hex_detail(h3: str, setor: str = Query(...)) -> dict:
    """Tudo sobre um hexágono em um setor: score, fatores, série histórica e entorno."""
    store.sector(setor)
    i = store.index.get(h3)
    if i is None:
        raise HTTPException(404, f"Hexágono fora da grade: {h3}")
    d = store.details[setor][i]
    fatores = [{"key": f["key"], "label": f["label"], "delta_pp": v}
               for f, v in zip(store.meta["fatores"], d["fatores"])]
    fatores.sort(key=lambda f: -abs(f["delta_pp"]))
    out = store.hex_summary(i, setor)
    out.update({
        # Campos sem fonte no landing atual vêm nulos (o landing real ainda não tem renda nem empregos).
        "entorno": {k: store.hexes[i].get(k) for k in
                    ("populacao", "pop_r1", "renda_r1", "publico_alvo_pct", "empregos_r1", "nao_residenciais_r1",
                     "dist_estacao_km", "pct_60_mais", "pct_0_14", "pct_apartamento", "moradores_por_domicilio")},
        "modelos": {"gbdt": d["p_gbdt"], "gnn": d["p_gnn"]},
        "concorrentes_hex": d["conc_r0"], "concorrentes_r2": d["conc_r2"],
        "aberturas_24m": d["aberturas_24m"], "rotatividade": d["rotatividade"],
        "fatores": fatores,
        "serie": {"labels": store.meta["serie_labels"], "valores": d["serie"]},
    })
    return out


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("DATABRICKS_APP_PORT", os.environ.get("PORT", "8000")))
    uvicorn.run(app, host="0.0.0.0", port=port)
