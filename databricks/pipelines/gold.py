# DESENHO DE PRODUÇÃO · Lakeflow Spark Declarative Pipelines · camada GOLD
#
# NÃO faz parte do fluxo local e nunca foi executado. Equivale a `build_gold` de
# src/geoscore/lakehouse/run.py: o SQL é exatamente o mesmo, vindo de transforms.py.

from pyspark import pipelines as dp

from geoscore.lakehouse import transforms as T

HISTORY_START = spark.conf.get("geoscore.history_start", "2000-01-01")
TRAIN_START = spark.conf.get("geoscore.train_start", "2012-01-01")


@dp.materialized_view(name="gold_hex_setor_mes", table_properties={"quality": "gold"}, cluster_by=["mes", "setor"],
                      comment="Estado mensal por hexágono e setor: ativos, aberturas e encerramentos, com anéis 0 a 2.")
@dp.expect("ativos_nao_negativos", "conc_r0 >= 0")
def gold_hex_setor_mes():
    return spark.sql(T.hex_setor_mes_sql("silver_estabelecimentos", "silver_hex_contexto", HISTORY_START))


@dp.materialized_view(name="gold_treino", table_properties={"quality": "gold"},
                      comment="Uma linha por estabelecimento com 24 meses observados; features do mês anterior à abertura.")
@dp.expect("rotulo_binario", "sobreviveu_24m IN (0, 1)")
def gold_treino():
    return spark.sql(T.treino_sql("silver_estabelecimentos", "silver_hex_contexto", "gold_hex_setor_mes", TRAIN_START))


@dp.materialized_view(name="gold_escoragem", table_properties={"quality": "gold"},
                      comment="Todo par (hexágono, setor) no último mês fechado.")
def gold_escoragem():
    return spark.sql(T.escoragem_sql("silver_hex_contexto", "gold_hex_setor_mes"))
