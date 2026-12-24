"""Sessão Spark local com Delta Lake e as funções de H3.

No Databricks nada disto é necessário: a sessão já existe, as tabelas já são Delta e as
funções `h3_*` são nativas. Aqui elas são UDFs feitas com a biblioteca h3, com o mesmo nome e
a mesma assinatura, para que o SQL de transforms.py seja literalmente o mesmo nos dois lugares.
"""
from __future__ import annotations

import os
import sys

import h3
from pyspark.sql import SparkSession
from pyspark.sql.types import ArrayType, IntegerType, StringType, StructField, StructType


def local_spark(app: str = "geoscore-lakehouse", memory: str | None = None) -> SparkSession:
    """Spark local com o catálogo Delta. Requer Java 8, 11 ou 17."""
    from delta import configure_spark_with_delta_pip

    memory = memory or os.environ.get("GEOSCORE_SPARK_MEMORY", "4g")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)   # as UDFs precisam do mesmo Python do driver
    builder = (
        SparkSession.builder.master("local[*]").appName(app)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    register_h3(spark)
    return spark


def register_h3(spark: SparkSession) -> None:
    spark.udf.register(
        "h3_longlatash3string",
        lambda lon, lat, res: h3.latlng_to_cell(lat, lon, res) if lon is not None and lat is not None else None,
        StringType())
    spark.udf.register("h3_toparent", lambda cell, res: h3.cell_to_parent(cell, res) if cell else None, StringType())
    spark.udf.register(
        "h3_kringdistances",
        lambda cell, k: [(n, d) for d in range(k + 1) for n in h3.grid_ring(cell, d)],
        ArrayType(StructType([StructField("cellid", StringType()), StructField("distance", IntegerType())])))
