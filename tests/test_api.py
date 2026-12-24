"""Contrato da API sobre os artefatos gerados pelo pipeline.

Roda sobre o conjunto padrão (app/data) ou sobre outro, indicado por GEOSCORE_DATA_DIR:

    GEOSCORE_DATA_DIR=app/data_real pytest tests/test_api.py
"""
import os
from pathlib import Path

import pytest

DATA = Path(os.environ.get("GEOSCORE_DATA_DIR", Path(__file__).resolve().parents[1] / "app" / "data"))
pytestmark = pytest.mark.skipif(not (DATA / "meta.json").exists(), reason="rode o pipeline antes")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    import app as geoscore_app
    return TestClient(geoscore_app.app)


@pytest.fixture(scope="module")
def meta(client):
    return client.get("/api/meta").json()


def test_meta_declara_a_origem_dos_dados(meta):
    assert meta["dados"]["modo"] in ("sintetico", "real") and meta["dados"]["aviso"]
    assert meta["dados"]["qualidade"] and all({"label", "valor"} <= set(q) for q in meta["dados"]["qualidade"])
    assert meta["setores"] and meta["modelo"]["campeao"] in ("gbdt", "gnn")


def test_scores_alinhados_com_a_grade(client, meta):
    n = len(client.get("/api/hexes").json())
    grid = client.get("/api/grid").json()
    assert len(grid["features"]) == n
    assert [f["id"] for f in grid["features"]] == list(range(n))
    for sector in meta["setores"][:2]:
        sc = client.get(f"/api/scores/{sector['key']}").json()
        assert all(len(v) == n for v in sc.values())
        opp = [v for v in sc["oportunidade"] if v is not None]
        assert min(opp) >= 0 and max(opp) <= 100
        # sem score de oportunidade, também não há sobrevivência exibida
        assert all((o is None) == (p is None) for o, p in zip(sc["oportunidade"], sc["sobrevivencia"]))


def test_ranking_e_detalhe(client, meta):
    setor = meta["setores"][-1]["key"]
    top = client.get(f"/api/ranking/{setor}?limit=5").json()
    assert [r["posicao"] for r in top] == [1, 2, 3, 4, 5]
    assert top[0]["oportunidade"] >= top[-1]["oportunidade"]
    d = client.get(f"/api/hex/{top[0]['h3']}", params={"setor": setor}).json()
    assert d["posicao"] == 1
    assert len(d["fatores"]) == len(meta["fatores"]) >= 3
    assert d["entorno"]["pop_r1"] > 0
    assert len(d["serie"]["labels"]) == len(d["serie"]["valores"])
    assert abs(d["fatores"][0]["delta_pp"]) >= abs(d["fatores"][-1]["delta_pp"])


def test_erros(client, meta):
    setor = meta["setores"][0]["key"]
    assert client.get("/api/scores/setor_que_nao_existe").status_code == 404
    assert client.get("/api/hex/naoexiste", params={"setor": setor}).status_code == 404
    assert client.get(f"/api/ranking/{setor}?limit=0").status_code == 422
