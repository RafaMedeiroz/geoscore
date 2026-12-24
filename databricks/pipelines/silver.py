# DESENHO DE PRODUÇÃO · Lakeflow Spark Declarative Pipelines · camada SILVER
#
# NÃO faz parte do fluxo local e nunca foi executado. Equivale a `build_silver` de
# src/geoscore/lakehouse/run.py, trocando:
#   scd2.apply_snapshot (MERGE)   ->  dp.create_auto_cdc_flow(stored_as_scd_type=2)
#   Quality.expect                ->  @dp.expect / @dp.expect_or_drop
#   UDFs de H3                    ->  funções H3 nativas (mesmo nome, nada muda no SQL)

from pyspark import pipelines as dp
from pyspark.sql import functions as F

from geoscore.lakehouse import transforms as T

H3_RES = int(spark.conf.get("geoscore.h3_res", "8"))
MUNICIPIO_TOM = spark.conf.get("geoscore.municipio_tom", "7107")
MUNICIPIO_IBGE = spark.conf.get("geoscore.municipio_ibge", "3550308")


@dp.temporary_view(name="estabelecimentos_limpos")
@dp.expect_or_drop("cnpj_valido", "length(cnpj) = 14")
@dp.expect_or_drop("data_inicio_valida", "data_inicio_atividade IS NOT NULL")
@dp.expect_or_drop("situacao_conhecida", "situacao_cadastral IS NOT NULL AND situacao_codigo <> 1")
@dp.expect("cep_com_8_digitos", "length(cep) = 8")
@dp.expect("encerramento_depois_da_abertura", "NOT encerrada OR data_situacao_cadastral >= data_inicio_atividade")
def estabelecimentos_limpos():
    return T.clean_estabelecimentos(spark.readStream.table("bronze_cnpj_estabelecimentos"), MUNICIPIO_TOM)


dp.create_streaming_table(
    name="silver_estabelecimentos_scd2",
    comment="Histórico da situação cadastral e do endereço de cada estabelecimento (SCD tipo 2).",
    table_properties={"quality": "silver"},
    cluster_by=["cnpj"],
)
dp.create_auto_cdc_flow(
    target="silver_estabelecimentos_scd2",
    source="estabelecimentos_limpos",
    keys=["cnpj"],
    sequence_by=F.col("_referencia"),
    stored_as_scd_type=2,
    track_history_column_list=["situacao_codigo", "data_situacao_cadastral", "cep", "numero",
                               "cnae_fiscal_principal"],
)


@dp.materialized_view(name="silver_cnefe_pontos", comment="Um ponto por (CEP, número) a partir do CNEFE.")
def silver_cnefe_pontos():
    return T.cnefe_pontos(spark.read.table("bronze_cnefe_enderecos"), MUNICIPIO_IBGE)


@dp.materialized_view(name="silver_cep_centroide", comment="Centroide (mediana) de cada CEP.")
def silver_cep_centroide():
    return T.cep_centroide(spark.read.table("bronze_cnefe_enderecos"), MUNICIPIO_IBGE)


@dp.materialized_view(name="silver_estabelecimentos", table_properties={"quality": "silver"}, cluster_by=["h3", "setor"],
                      comment="Versão corrente de cada estabelecimento, geocodificada e indexada em H3.")
@dp.expect_or_drop("geocodificado", "h3 IS NOT NULL")
def silver_estabelecimentos():
    return T.geocode_estabelecimentos(
        spark.read.table("silver_estabelecimentos_scd2").where("__END_AT IS NULL"),
        spark.read.table("silver_cnefe_pontos"), spark.read.table("silver_cep_centroide"), H3_RES)


@dp.materialized_view(name="silver_setor_hex", table_properties={"quality": "silver"},
                      comment="Ponte setor censitário -> hexágono: parcela dos domicílios de cada setor em cada hexágono.")
def silver_setor_hex():
    return spark.sql(T.setor_hex_sql("bronze_cnefe_enderecos", MUNICIPIO_IBGE, H3_RES))


@dp.materialized_view(name="silver_hex_contexto", table_properties={"quality": "silver"},
                      comment="População do Censo 2022 por hexágono H3 (alocação pelos domicílios do CNEFE).")
@dp.expect("populacao_nao_negativa", "populacao >= 0")
def silver_hex_contexto():
    return spark.sql(T.hex_contexto_sql("silver_setor_hex", "bronze_censo_setores", MUNICIPIO_IBGE))


@dp.materialized_view(name="silver_hex_perfil", table_properties={"quality": "silver"},
                      comment="Perfil dos moradores por hexágono: faixas etárias e tipo de domicílio (Censo 2022).")
@dp.expect("contagens_nao_negativas", "pessoas >= 0 AND dom_ocupados >= 0")
def silver_hex_perfil():
    return spark.sql(T.hex_perfil_sql("silver_setor_hex", "bronze_censo_demografia", "bronze_censo_domicilio1"))
