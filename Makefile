PY := .venv/bin/python

.PHONY: setup app test lint tipos check ingest-smoke ingest real real-fast lake validacao demo demo-fast demo-app

setup:            ## cria .venv com as versões exatas do uv.lock (requer uv; para o lakehouse, Java 8, 11 ou 17)
	uv sync --locked --extra app --extra dev

app:              ## o app com o dado real de São Paulo (app/data, já versionado), em http://localhost:8000
	$(PY) -m uvicorn app:app --app-dir app --port 8000

test:             ## todos os testes; os de Spark são pulados se não houver Java compatível
	$(PY) -m pytest -q

lint:             ## ruff: erros, imports, linhas de até 120 colunas
	$(PY) -m ruff check src app tests

tipos:            ## mypy sobre src/geoscore e o app
	$(PY) -m mypy

check: lint tipos test   ## o mesmo que a CI roda

# ---- dado real: Receita Federal e IBGE ------------------------------------------------------
ingest-smoke:     ## amostra de 4 MB de cada fonte, para testar rede e layout (segundos)
	$(PY) -m geoscore.ingest --dest data/landing_amostra --smoke-mb 4 --parts 1,5

ingest:           ## São Paulo completo: baixa ~6,6 GB e grava ~540 MB (uns 25 min)
	$(PY) -m geoscore.ingest --dest data/landing_real --workers 4 --censo-temas basico,demografia,domicilio1

real:             ## landing real -> lakehouse (Spark + Delta) -> modelos -> app/data (~11 min; rode `make ingest` antes)
	GEOSCORE_SPARK_MEMORY=6g $(PY) -m geoscore.pipeline --source real

real-fast:        ## reaproveita lakehouse e métricas; refaz treino final e exportação (~2 min)
	$(PY) -m geoscore.pipeline --source real --skip-lake --skip-cv

lake:             ## só o lakehouse real; rodar duas vezes mostra que a carga é incremental
	GEOSCORE_SPARK_MEMORY=6g $(PY) -m geoscore.lakehouse --landing data/landing_real --lake data/lake_real

validacao:        ## estudo de validação sobre os extratos do dado real (~30 min com a rede de grafos; rode `make real` antes)
	$(PY) -m geoscore.estudo --source real --registrar docs/resultados/validacao_real.json
	$(PY) -m geoscore.relatorio docs/resultados/validacao_real.json docs/validacao.md --readme README.md

# ---- cidade sintética: o mesmo fluxo, sem baixar nada ---------------------------------------
demo:             ## gera a cidade, roda lakehouse e modelos e grava app/data_sintetico (~8 min)
	$(PY) -m geoscore.pipeline

demo-fast:        ## reaproveita lakehouse e métricas da cidade sintética (~2 min)
	$(PY) -m geoscore.pipeline --skip-lake --skip-cv

demo-app:         ## o app com a cidade sintética, em http://localhost:8002
	GEOSCORE_DATA_DIR=app/data_sintetico $(PY) -m uvicorn app:app --app-dir app --port 8002
