"""Histórico SCD tipo 2 com MERGE do Delta Lake.

Equivalente local do `create_auto_cdc_flow(..., stored_as_scd_type=2)` do Lakeflow: cada mês de
referência da Receita chega como um retrato completo, e só abre nova versão de um
estabelecimento quando alguma coluna acompanhada muda. As colunas de vigência têm os mesmos
nomes que o Databricks gera (`__START_AT`, `__END_AT`), então quem consome a tabela não muda.

Limites assumidos: as referências entram em ordem crescente, e uma chave que some do retrato
não é encerrada (na base da Receita os baixados continuam no arquivo).
"""
from __future__ import annotations

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def applied_refs(spark: SparkSession, path: str) -> set[str]:
    if not DeltaTable.isDeltaTable(spark, path):
        return set()
    return {r[0] for r in spark.read.format("delta").load(path).select("_referencia").distinct().collect()}


def apply_snapshot(spark: SparkSession, path: str, snapshot: DataFrame, ref: str,
                   key: str, tracked: list[str]) -> dict:
    """Aplica o retrato de uma referência. Devolve quantas versões foram abertas e encerradas.

    Um único MERGE, portanto atômico: as linhas alteradas entram duas vezes na origem. Com a
    chave preenchida, casam com a versão vigente e a encerram (ou, se a chave é nova, são
    inseridas). Com a chave nula, nunca casam e viram a nova versão vigente.
    """
    snapshot = snapshot.withColumn("__START_AT", F.lit(ref)).withColumn("__END_AT", F.lit(None).cast("string"))
    if not DeltaTable.isDeltaTable(spark, path):
        snapshot.write.format("delta").save(path)
        return {"referencia": ref, "novos": snapshot.count(), "alterados": 0}

    target = DeltaTable.forPath(spark, path)
    ultima = target.toDF().agg(F.max("__START_AT")).first()
    last = None if ultima is None else ultima[0]
    if last is not None and ref <= last:
        raise ValueError(f"Referência {ref} não é posterior à última aplicada ({last}).")

    current = target.toDF().where("__END_AT IS NULL").select(key, *[F.col(c).alias(f"_t_{c}") for c in tracked])
    same = [F.col(c).eqNullSafe(F.col(f"_t_{c}")) for c in tracked]
    all_same = same[0]
    for cond in same[1:]:
        all_same = all_same & cond
    joined = snapshot.join(current.withColumnRenamed(key, "_t_key"), F.col(key) == F.col("_t_key"), "left")
    staged = (joined.where(F.col("_t_key").isNull() | ~all_same)
              .withColumn("_existia", F.col("_t_key").isNotNull())
              .drop("_t_key", *[f"_t_{c}" for c in tracked]).cache())
    stats = {"referencia": ref,
             "novos": staged.where("NOT _existia").count(),
             "alterados": staged.where("_existia").count()}

    data_cols = [c for c in snapshot.columns]
    source = (staged.withColumn("_merge_key", F.col(key))
              .unionByName(staged.where("_existia").withColumn("_merge_key", F.lit(None).cast("string"))))
    (target.alias("t")
     .merge(source.alias("s"), f"t.{key} = s._merge_key AND t.__END_AT IS NULL")
     .whenMatchedUpdate(set={"__END_AT": F.lit(ref)})
     .whenNotMatchedInsert(values={c: F.col(f"s.{c}") for c in data_cols})
     .execute())
    staged.unpersist()
    return stats
