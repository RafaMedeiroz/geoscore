# DESENHO DE PRODUÇÃO · Lakeflow Spark Declarative Pipelines · camada BRONZE
#
# Este arquivo NÃO faz parte do fluxo local e nunca foi executado. Ele mostra como a etapa
# `load_bronze` de src/geoscore/lakehouse/run.py ficaria no Databricks: o controle manual de
# "quais referências já carreguei" vira Auto Loader, e a tabela Delta passa a ser gerenciada
# pelo Unity Catalog. A lógica de limpeza e o schema são os mesmos do fluxo local.

from pyspark import pipelines as dp

from geoscore.lakehouse import transforms as T

LANDING = spark.conf.get("geoscore.landing_path")


@dp.table(
    name="bronze_cnpj_estabelecimentos",
    comment="Estabelecimentos da base aberta de CNPJ, um registro por CNPJ por mês de referência.",
    table_properties={"quality": "bronze"},
    cluster_by=["_referencia"],
)
def bronze_cnpj_estabelecimentos():
    return T.with_ingest_metadata(
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .options(header="false", **T.CSV_OPTIONS)
        .schema(T.ESTAB_SCHEMA)
        .load(f"{LANDING}/cnpj/estabelecimentos/")
        .drop(*T.ESTAB_DROP)
    )


@dp.table(name="bronze_cnefe_enderecos", comment="CNEFE (Censo 2022): endereços com coordenadas.",
          table_properties={"quality": "bronze"})
def bronze_cnefe_enderecos():
    return (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv")
            .options(header="true", **T.CSV_OPTIONS).load(f"{LANDING}/cnefe/"))


@dp.table(name="bronze_censo_setores", comment="Censo 2022: agregados básicos por setor censitário.",
          table_properties={"quality": "bronze"})
def bronze_censo_setores():
    return (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv")
            .options(header="true", **T.CSV_OPTIONS).load(f"{LANDING}/censo/basico/"))


@dp.table(name="bronze_censo_demografia", comment="Censo 2022: população por faixa etária, por setor censitário.",
          table_properties={"quality": "bronze"})
def bronze_censo_demografia():
    return (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv")
            .options(header="true", **T.CSV_OPTIONS).load(f"{LANDING}/censo/demografia/"))


@dp.table(name="bronze_censo_domicilio1", comment="Censo 2022: domicílios por tipo e número de moradores, por setor censitário.",
          table_properties={"quality": "bronze"})
def bronze_censo_domicilio1():
    return (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv")
            .options(header="true", **T.CSV_OPTIONS).load(f"{LANDING}/censo/domicilio1/"))
