"""Executor do lakehouse local: landing -> bronze -> silver -> gold em tabelas Delta.

    python -m geoscore.lakehouse --landing data/landing --lake data/lake

Cada execução é incremental e idempotente: só os meses de referência ainda não carregados
entram na bronze e no histórico SCD2; rodar de novo sem dado novo não muda nada. As tabelas
de dimensão e a gold são recalculadas por inteiro, como uma materialized view.

Correspondência com a solução em Databricks (ver databricks/README.md):

    leitura em lote + controle por referência   ->  Auto Loader
    scd2.apply_snapshot (MERGE do Delta)         ->  create_auto_cdc_flow, SCD tipo 2
    _expect (conta e descarta)                   ->  expectations do Lakeflow
    UDFs de H3                                   ->  funções H3 nativas
    este módulo                                  ->  pipeline declarativo + job
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql import functions as F

from .. import config
from . import scd2
from . import transforms as T
from .session import local_spark

SCD2_TRACKED = ["situacao_codigo", "data_situacao_cadastral", "cep", "numero", "cnae_fiscal_principal"]


class Lake:
    """Caminhos e leitura/escrita das tabelas Delta de uma pasta de lakehouse."""

    def __init__(self, spark: SparkSession, root: str | Path):
        self.spark = spark
        self.root = Path(root)

    def path(self, layer: str, name: str) -> str:
        return str(self.root / layer / name)

    def exists(self, layer: str, name: str) -> bool:
        return (self.root / layer / name / "_delta_log").exists()

    def read(self, layer: str, name: str) -> DataFrame:
        return self.spark.read.format("delta").load(self.path(layer, name))

    def write(self, df: DataFrame, layer: str, name: str, mode: str = "overwrite",
              partition: str | None = None) -> DataFrame:
        writer = df.write.format("delta").mode(mode).option("overwriteSchema", "true")
        if partition:
            writer = writer.partitionBy(partition)
        writer.save(self.path(layer, name))
        return self.read(layer, name)

    def view(self, layer: str, name: str, alias: str | None = None) -> DataFrame:
        df = self.read(layer, name)
        df.createOrReplaceTempView(alias or f"{layer}_{name}")
        return df


class Quality:
    """Expectativas de qualidade: conta as linhas que violam cada regra e registra o resultado."""

    def __init__(self):
        self.results: list[dict] = []

    def expect(self, df: DataFrame, table: str, rule: str, condition: str, drop: bool) -> DataFrame:
        """Chame sobre um DataFrame em cache ou já materializado: cada regra dispara uma contagem."""
        failed = df.where(f"NOT coalesce({condition}, false)").count()
        self.results.append({"tabela": table, "regra": rule, "condicao": condition,
                             "violacoes": failed, "acao": "descarta" if drop else "avisa"})
        return df.where(condition) if drop and failed else df


def _log(msg: str) -> None:
    print(msg, flush=True)


def _one(df: DataFrame) -> Row:
    """A linha única de um agregado sem GROUP BY."""
    row = df.first()
    assert row is not None
    return row


def _csv(spark: SparkSession, path: str, header: bool, schema=None) -> DataFrame:
    reader = spark.read.options(header=str(header).lower(), **T.CSV_OPTIONS)
    return (reader.schema(schema) if schema is not None else reader).csv(path)


# ------------------------------------------------------------------------------ bronze
def load_bronze(lake: Lake, landing: Path) -> dict:
    spark = lake.spark
    refs = sorted(m.group(1) for d in (landing / "cnpj" / "estabelecimentos").glob("ref=*")
                  if (m := re.fullmatch(r"ref=(\d{4}-\d{2})", d.name)))
    if not refs:
        raise SystemExit(f"Nenhuma pasta ref=AAAA-MM em {landing}/cnpj/estabelecimentos. "
                         "Gere ou ingira o landing antes.")
    loaded = ({r[0] for r in lake.read("bronze", "cnpj_estabelecimentos").select("_referencia").distinct().collect()}
              if lake.exists("bronze", "cnpj_estabelecimentos") else set())
    new_refs = [r for r in refs if r not in loaded]
    for ref in new_refs:
        df = _csv(spark, str(landing / "cnpj" / "estabelecimentos" / f"ref={ref}"), False, T.ESTAB_SCHEMA)
        df = T.with_ingest_metadata(df.drop(*T.ESTAB_DROP))
        lake.write(df, "bronze", "cnpj_estabelecimentos", mode="append", partition="_referencia")
        _log(f"  bronze.cnpj_estabelecimentos  + referência {ref}")
    if not new_refs:
        _log("  bronze.cnpj_estabelecimentos  nenhuma referência nova "
             f"(já carregadas: {', '.join(sorted(loaded))})")

    # Fontes sem mês de referência: só são regravadas quando os arquivos do landing mudam.
    static = {"cnefe_enderecos": landing / "cnefe", "censo_setores": landing / "censo" / "basico",
              "censo_demografia": landing / "censo" / "demografia",
              "censo_domicilio1": landing / "censo" / "domicilio1",
              "contexto_extra": landing / "contexto", "contexto_municipio": landing / "contexto_municipio"}
    seen_path = lake.root / "_bronze_fontes.json"
    seen = json.loads(seen_path.read_text()) if seen_path.exists() else {}
    loaded_now, present = [], []
    for name, folder in static.items():
        if not folder.exists():
            continue
        present.append(name)
        signature = sorted([f.name, f.stat().st_size, int(f.stat().st_mtime)]
                           for f in folder.iterdir() if f.is_file())
        if seen.get(name) == signature and lake.exists("bronze", name):
            continue
        lake.write(_csv(spark, str(folder), True), "bronze", name)
        seen[name] = signature
        loaded_now.append(name)
    lake.root.mkdir(parents=True, exist_ok=True)
    seen_path.write_text(json.dumps(seen, indent=2))
    _log("  fontes sem referência: "
         + (", ".join(f"bronze.{n}" for n in loaded_now) if loaded_now else "nada mudou no landing"))
    return {"referencias": refs, "novas": new_refs, "contexto_extra": "contexto_extra" in present,
            "contexto_municipio": "contexto_municipio" in present,
            "perfil_censitario": {"censo_demografia", "censo_domicilio1"} <= set(present)}


# ------------------------------------------------------------------------------ silver
def build_silver(lake: Lake, q: Quality, refs: list[str], tom: str | None, ibge: str | None, h3_res: int,
                 has_extra: bool, has_mun: bool = False, rules: list[dict] | None = None, uf: str | None = None,
                 has_perfil: bool = False) -> dict:
    """`refs` são todas as referências presentes na bronze; só as ainda não aplicadas entram no SCD2."""
    spark = lake.spark
    scd2_path = lake.path("silver", "estabelecimentos_scd2")
    scd2_stats = []
    pending = sorted(set(refs) - scd2.applied_refs(spark, scd2_path))
    for ref in pending:
        bronze = lake.read("bronze", "cnpj_estabelecimentos").where(F.col("_referencia") == ref)
        limpos = T.clean_estabelecimentos(bronze, tom, rules, uf).cache()
        tabela = "silver.estabelecimentos_scd2"
        limpos = q.expect(limpos, tabela, "cnpj_valido", "length(cnpj) = 14", drop=True)
        limpos = q.expect(limpos, tabela, "data_inicio_valida", "data_inicio_atividade IS NOT NULL", drop=True)
        limpos = q.expect(limpos, tabela, "situacao_conhecida",
                          "situacao_cadastral IS NOT NULL AND situacao_codigo <> 1", drop=True)
        limpos = q.expect(limpos, tabela, "cep_com_8_digitos", "length(cep) = 8", drop=False)
        limpos = q.expect(limpos, tabela, "encerramento_depois_da_abertura",
                          "NOT encerrada OR data_situacao_cadastral >= data_inicio_atividade", drop=False)
        stats = scd2.apply_snapshot(spark, scd2_path, limpos.dropDuplicates(["cnpj"]), ref, "cnpj", SCD2_TRACKED)
        scd2_stats.append(stats)
        spark.catalog.clearCache()
        _log(f"  silver.estabelecimentos_scd2  ref {ref}: {stats['novos']:,} novos, "
             f"{stats['alterados']:,} com nova versão")
    if not pending:
        _log("  silver.estabelecimentos_scd2  sem referência nova")

    cnefe = lake.read("bronze", "cnefe_enderecos")
    pontos = lake.write(T.cnefe_pontos(cnefe, ibge), "silver", "cnefe_pontos")
    centroides = lake.write(T.cep_centroide(cnefe, ibge), "silver", "cep_centroide")

    # No recorte estadual há mais CEPs fora do CNEFE: o prefixo de 5 dígitos entra como terceiro nível.
    prefixos = None if ibge else lake.write(T.cep_centroide(cnefe, ibge, digitos=5), "silver", "cep5_centroide")
    atual = lake.read("silver", "estabelecimentos_scd2").where("__END_AT IS NULL")
    geocod = T.geocode_estabelecimentos(atual, pontos, centroides, h3_res, prefixos).cache()
    por_setor = {r[0]: r[1] for r in geocod.groupBy("setor").count().collect()}
    geocode = {r[0]: r[1] for r in geocod.groupBy("geocode_qualidade").count().collect()}
    estab = q.expect(geocod, "silver.estabelecimentos", "geocodificado", "h3 IS NOT NULL", drop=True)
    lake.write(estab, "silver", "estabelecimentos")
    geocod.unpersist()
    _log(f"  silver.estabelecimentos       geocodificação: {geocode}")

    lake.view("bronze", "cnefe_enderecos")
    lake.view("bronze", "censo_setores")
    if has_extra:
        lake.view("bronze", "contexto_extra")
    if has_mun:
        lake.view("bronze", "contexto_municipio")
    # A ponte setor -> hexágono é materializada uma vez e serve à população e ao perfil censitário.
    lake.write(spark.sql(T.setor_hex_sql("bronze_cnefe_enderecos", ibge, h3_res)), "silver", "setor_hex")
    lake.view("silver", "setor_hex")
    ctx = spark.sql(T.hex_contexto_sql("silver_setor_hex", "bronze_censo_setores", ibge,
                                       "bronze_contexto_extra" if has_extra else None,
                                       "bronze_contexto_municipio" if has_mun else None))
    ctx = lake.write(ctx, "silver", "hex_contexto")
    q.expect(ctx, "silver.hex_contexto", "populacao_nao_negativa", "populacao >= 0", drop=False)
    tot = _one(ctx.agg(F.count("*"), F.sum("populacao"), F.sum("setores_sem_censo")))
    _log(f"  silver.hex_contexto           {tot[0]:,} hexágonos, {int(tot[1]):,} pessoas alocadas")
    if has_perfil:
        lake.view("bronze", "censo_demografia")
        lake.view("bronze", "censo_domicilio1")
        perfil = lake.write(spark.sql(T.hex_perfil_sql("silver_setor_hex", "bronze_censo_demografia",
                                                       "bronze_censo_domicilio1")), "silver", "hex_perfil")
        pf = _one(perfil.agg(F.sum("pessoas"), F.sum("idade_60_mais"), F.sum("dom_ocupados"),
                             F.sum("dom_apartamento")))
        _log(f"  silver.hex_perfil             {int(pf[0]):,} pessoas com faixa etária, "
             f"{pf[1] / pf[0]:.1%} com 60 anos ou mais; {pf[3] / pf[2]:.1%} dos domicílios são apartamentos")
    comercio = build_comercio_geral(lake, q, max(refs), centroides, tom, h3_res, rules, uf)
    return {"scd2": scd2_stats, "geocodificacao": geocode, "por_setor": por_setor, "hexagonos": tot[0],
            "populacao": int(tot[1]), "pares_setor_hex_sem_censo": int(tot[2]), "comercio_geral": comercio}


def build_comercio_geral(lake: Lake, q: Quality, ref: str, centroides: DataFrame, tom: str | None, h3_res: int,
                         rules: list[dict] | None, uf: str | None) -> dict | None:
    """silver.comercio_geral: todos os estabelecimentos do recorte, de qualquer atividade.

    Só é gravada quando o landing traz atividades além dos setores do estudo. A cidade sintética
    e os landings de teste não trazem: neles as features de entorno ficam de fora, como qualquer
    outra feature sem fonte.
    """
    bronze = lake.read("bronze", "cnpj_estabelecimentos").where(F.col("_referencia") == ref)
    geral = T.comercio_geral(bronze, centroides, h3_res, tom, rules, uf)
    if geral.where("setor IS NULL").limit(1).count() == 0:
        _log("  silver.comercio_geral         o landing só traz os setores do estudo: sem features de entorno")
        return None
    geral = lake.write(geral, "silver", "comercio_geral")
    q.expect(geral, "silver.comercio_geral", "geocodificado_pelo_cep", "h3 IS NOT NULL", drop=False)
    n = _one(geral.agg(F.count("*"), F.count("h3"), F.count("setor"), F.countDistinct("segmento")))
    _log(f"  silver.comercio_geral         {n[0]:,} estabelecimentos de qualquer atividade (ref {ref}), "
         f"{n[1] / n[0]:.1%} localizados pelo CEP, {n[3]} segmentos")
    return {"referencia": ref, "estabelecimentos": n[0], "geocodificados": n[1], "dos_setores_do_estudo": n[2],
            "segmentos": n[3]}


# ------------------------------------------------------------------------------ gold
def build_gold(lake: Lake, q: Quality, as_of: str, history_start: str, train_start: str, min_pop: int = 0,
               has_comercio: bool = False) -> dict:
    spark = lake.spark
    lake.view("silver", "estabelecimentos")
    lake.view("silver", "hex_contexto")
    as_of_sql = f"DATE'{as_of}'"
    painel = spark.sql(T.hex_setor_mes_sql("silver_estabelecimentos", "silver_hex_contexto", history_start,
                                           as_of_sql, min_pop))
    painel = lake.write(painel, "gold", "hex_setor_mes")
    q.expect(painel, "gold.hex_setor_mes", "ativos_nao_negativos", "conc_r0 >= 0", drop=False)
    painel.createOrReplaceTempView("gold_hex_setor_mes")

    treino = spark.sql(T.treino_sql("silver_estabelecimentos", "silver_hex_contexto", "gold_hex_setor_mes",
                                    train_start, as_of_sql))
    treino = lake.write(treino, "gold", "treino")
    q.expect(treino, "gold.treino", "rotulo_binario", "sobreviveu_24m IN (0, 1)", drop=False)
    escoragem = lake.write(spark.sql(T.escoragem_sql("silver_hex_contexto", "gold_hex_setor_mes")),
                           "gold", "escoragem")

    p = _one(painel.agg(F.count("*"), F.min("mes"), F.max("mes")))
    t = _one(treino.agg(F.count("*"), F.countDistinct("cnpj"), F.avg("sobreviveu_24m")))
    q.results.append({"tabela": "gold.treino", "regra": "um_cnpj_por_linha",
                      "condicao": "count(*) = count(DISTINCT cnpj)", "violacoes": t[0] - t[1], "acao": "avisa"})
    _log(f"  gold.hex_setor_mes            {p[0]:,} linhas, de {p[1]} a {p[2]}")
    _log(f"  gold.treino                   {t[0]:,} linhas, sobrevivência em 24 meses "
         f"{'n/d' if t[2] is None else format(t[2], '.1%')}")
    _log(f"  gold.escoragem                {escoragem.count():,} pares hexágono-setor")
    out = {"painel_linhas": p[0], "primeiro_mes": str(p[1]), "ultimo_mes": str(p[2]),
           "treino_linhas": t[0], "sobrevivencia_24m": None if t[2] is None else float(t[2])}
    if has_comercio:
        lake.view("silver", "comercio_geral")
        segmentos = lake.write(spark.sql(T.hex_segmento_mes_sql("silver_comercio_geral", history_start, as_of_sql)),
                               "gold", "hex_segmento_mes")
        q.expect(segmentos, "gold.hex_segmento_mes", "contagens_nao_negativas",
                 "aberturas >= 0 AND baixas >= 0 AND aberturas_falharam_24m <= aberturas", drop=False)
        g = _one(segmentos.agg(F.count("*"), F.sum("aberturas"), F.sum("baixas")))
        _log(f"  gold.hex_segmento_mes         {g[0]:,} linhas (hexágono × segmento × mês com evento), "
             f"{g[1]:,} aberturas e {g[2]:,} encerramentos")
        out["segmento_linhas"] = g[0]
    return out


# ------------------------------------------------------------------------------ execução
def run(landing: str | Path, lake_dir: str | Path, spark: SparkSession | None = None,
        tom: str | None = config.PROFILE.municipio_tom, ibge: str | None = config.PROFILE.municipio_ibge,
        h3_res: int = config.H3_RES, history_start: str = config.HISTORY_START + "-01",
        train_start: str = config.TRAIN_START + "-01", rules: list[dict] | None = None,
        uf: str = config.PROFILE.uf, min_pop: int = config.PROFILE.min_pop_grade) -> dict:
    """Roda as três camadas e devolve (e grava) o relatório de execução.

    Os padrões vêm do perfil ativo (ver config.py): município ou estado e setores.
    """
    if rules is None:
        rules = [{"key": s.key, "cnae": s.cnae} for s in config.SECTORS]
    landing = Path(landing)
    own_session = spark is None
    spark = spark or local_spark()
    lake = Lake(spark, lake_dir)
    q = Quality()
    t0 = time.time()

    _log("▸ Bronze")
    bronze = load_bronze(lake, landing)
    t_bronze = time.time()
    _log(f"▸ Silver  (bronze em {t_bronze - t0:.0f}s)")
    silver = build_silver(lake, q, bronze["referencias"], tom, ibge, h3_res, bronze["contexto_extra"],
                          bronze["contexto_municipio"], rules, uf, bronze["perfil_censitario"])
    t_silver = time.time()
    # A carga de referência AAAA-MM é extraída no início do mês: o último mês fechado é o anterior.
    as_of = max(bronze["referencias"]) + "-01"
    _log(f"▸ Gold  (silver em {t_silver - t_bronze:.0f}s; data de corte {as_of})")
    gold = build_gold(lake, q, as_of, history_start, train_start, min_pop,
                      has_comercio=silver["comercio_geral"] is not None)

    violations = [r for r in q.results if r["violacoes"]]
    for r in violations:
        _log(f"  qualidade: {r['tabela']} · {r['regra']}: {r['violacoes']:,} linhas ({r['acao']})")
    report = {
        "modo": "sintetico" if (landing / "_manifest" / "sintetico.json").exists() else "real",
        "landing": str(landing), "referencias": bronze["referencias"], "referencias_novas": bronze["novas"],
        "perfil": config.PROFILE.key, "data_de_corte": as_of, "contexto_extra": bronze["contexto_extra"],
        "contexto_municipio": bronze["contexto_municipio"], "perfil_censitario": bronze["perfil_censitario"],
        "silver": silver, "gold": gold, "qualidade": q.results,
        "segundos": round(time.time() - t0, 1),
        "executado_em": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    lake.root.mkdir(parents=True, exist_ok=True)
    (lake.root / "_relatorio.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    _log(f"  concluído em {report['segundos']:.0f}s · relatório em {lake.root / '_relatorio.json'}")
    if own_session:
        spark.stop()
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--landing", required=True, help="pasta gravada por geoscore.ingest ou pelo gerador sintético")
    ap.add_argument("--lake", required=True, help="pasta do lakehouse (tabelas Delta)")
    args = ap.parse_args(argv)
    run(args.landing, args.lake)


if __name__ == "__main__":
    main()
