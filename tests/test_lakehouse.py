"""Lakehouse local: transformações, SCD2 e execução incremental, em Spark + Delta de verdade.

Inclui o teste de paridade do caminho do produto: painel em SQL (gold) -> tensores -> features
precisa dar o mesmo resultado que a implementação de referência em NumPy, feita direto dos eventos.
"""
import json
from datetime import date

import h3
import pandas as pd
import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")

from geoscore import config, features, synth
from geoscore.lakehouse import run as lake_run
from geoscore.lakehouse import scd2
from geoscore.lakehouse import transforms as T
from geoscore.lakehouse.session import local_spark

CENTER = h3.latlng_to_cell(-23.5614, -46.6559, 8)
NEIGHBOR = sorted(h3.grid_ring(CENTER, 1))[0]


@pytest.fixture(scope="module")
def spark():
    try:
        session = local_spark("geoscore-testes", memory="2g")
    except Exception as err:      # sem Java compatível ou sem acesso aos jars do Delta
        pytest.skip(f"Spark local indisponível: {err}")
    yield session
    session.stop()


def _bronze_estab(spark, rows):
    cols = [c for c in T.ESTAB_COLS if c not in T.ESTAB_DROP] + ["_referencia"]
    base = {c: "" for c in cols} | {"cnpj_basico": "00000000", "cnpj_ordem": "0001", "cnpj_dv": "00",
                                     "situacao_cadastral": "02", "data_situacao_cadastral": "20200101",
                                     "data_inicio_atividade": "20200101", "cnae_fiscal_principal": "4771701",
                                     "cep": "01310100", "numero": "100", "municipio": "7107", "_referencia": "2026-12"}
    return spark.createDataFrame(pd.DataFrame([base | r for r in rows])[cols])


def test_limpeza_dos_estabelecimentos(spark):
    df = T.clean_estabelecimentos(_bronze_estab(spark, [
        {"cnpj_basico": "00000001", "numero": "1.330", "situacao_cadastral": "08", "data_situacao_cadastral": "20210315"},
        {"cnpj_basico": "00000002", "numero": "225 A", "situacao_cadastral": "04"},
        {"cnpj_basico": "00000003", "numero": "S/N", "situacao_cadastral": "02"},
        {"cnpj_basico": "00000004", "numero": "27-A", "situacao_cadastral": "03"},
        {"cnpj_basico": "00000005", "municipio": "6001"},                       # outro município
        {"cnpj_basico": "00000006", "cnae_fiscal_principal": "9602501"},        # setor fora do produto
    ]), "7107").toPandas().set_index("cnpj").sort_index()

    assert list(df.index) == ["00000001000100", "00000002000100", "00000003000100", "00000004000100"]
    assert df.loc["00000001000100", "numero"] == 1330 and df.loc["00000002000100", "numero"] == 225
    assert pd.isna(df.loc["00000003000100", "numero"]) and df.loc["00000004000100", "numero"] == 27
    assert df["situacao_cadastral"].tolist() == ["BAIXADA", "INAPTA", "ATIVA", "SUSPENSA"]
    assert df["encerrada"].tolist() == [True, True, False, False]
    assert df.loc["00000001000100", "data_situacao_cadastral"] == date(2021, 3, 15)


def test_geocodificacao_exata_centroide_e_ausente(spark):
    lat, lon = h3.cell_to_latlng(CENTER)
    cnefe = spark.createDataFrame(pd.DataFrame([
        {"COD_MUNICIPIO": "3550308", "CEP": "01310100", "NUM_ENDERECO": "100", "LATITUDE": str(lat), "LONGITUDE": str(lon), "NV_GEO_COORD": "1"},
        {"COD_MUNICIPIO": "3550308", "CEP": "01310100", "NUM_ENDERECO": "300", "LATITUDE": str(lat), "LONGITUDE": str(lon), "NV_GEO_COORD": "2"},
        {"COD_MUNICIPIO": "3550308", "CEP": "02020000", "NUM_ENDERECO": "50", "LATITUDE": "-23.50", "LONGITUDE": "-46.62", "NV_GEO_COORD": "6"},
    ]))
    atual = T.clean_estabelecimentos(_bronze_estab(spark, [
        {"cnpj_basico": "00000001", "cep": "01310100", "numero": "100"},     # CEP e número casam
        {"cnpj_basico": "00000002", "cep": "01310100", "numero": "999"},     # só o CEP casa
        {"cnpj_basico": "00000003", "cep": "09999999", "numero": "1"},       # CEP desconhecido
        {"cnpj_basico": "00000004", "cep": "02020000", "numero": "50"},      # coordenada só no nível do setor
    ]), "7107")
    out = T.geocode_estabelecimentos(atual, T.cnefe_pontos(cnefe, "3550308"), T.cep_centroide(cnefe, "3550308"), 8)
    got = out.toPandas().set_index("cnpj").sort_index()
    assert got["geocode_qualidade"].tolist() == ["exato", "centroide_cep", "nao_geocodificado", "nao_geocodificado"]
    assert got["h3"].tolist()[:2] == [CENTER, CENTER] and got["h3"].isna().tolist()[2:] == [True, True]


def test_populacao_repartida_pelos_domicilios(spark):
    a_lat, a_lon = h3.cell_to_latlng(CENTER)
    b_lat, b_lon = h3.cell_to_latlng(NEIGHBOR)
    addr = lambda setor, lat, lon, especie: {   # noqa: E731
        "COD_MUNICIPIO": "3550308", "COD_SETOR": setor + "P", "LATITUDE": str(lat), "LONGITUDE": str(lon),
        "NV_GEO_COORD": "1", "COD_ESPECIE": especie}
    setor1, setor2 = "355030800000001", "355030800000002"
    cnefe = [addr(setor1, a_lat, a_lon, "1")] * 3 + [addr(setor1, b_lat, b_lon, "1")] + \
            [addr(setor1, a_lat, a_lon, "6")] * 2 + [addr(setor2, b_lat, b_lon, "1")] * 2
    spark.createDataFrame(pd.DataFrame(cnefe)).createOrReplaceTempView("t_cnefe")
    spark.createDataFrame(pd.DataFrame([
        {"CD_SETOR": setor1, "CD_MUN": "3550308", "v0001": "400"},
        {"CD_SETOR": setor2, "CD_MUN": "3550308", "v0001": "90"},
        {"CD_SETOR": "355030800000003", "CD_MUN": "3550308", "v0001": "7777"},   # setor sem endereço no CNEFE
    ])).createOrReplaceTempView("t_censo")
    spark.createDataFrame(pd.DataFrame([{"h3": CENTER, "renda_pc": "4200", "empregos": "800", "dist_estacao_km": "0.4"}])) \
        .createOrReplaceTempView("t_extra")

    spark.sql(T.setor_hex_sql("t_cnefe", "3550308", 8)).createOrReplaceTempView("t_ponte")
    got = spark.sql(T.hex_contexto_sql("t_ponte", "t_censo", "3550308")).toPandas().set_index("h3")
    assert got.loc[CENTER, "populacao"] == 300                 # 3 de 4 domicílios do setor 1
    assert got.loc[NEIGHBOR, "populacao"] == 100 + 90          # 1 de 4 do setor 1 + todo o setor 2
    assert got["populacao"].sum() == 490                       # conserva a população dos setores cobertos
    assert got.loc[CENTER, "enderecos_nao_residenciais"] == 2
    assert got.loc[CENTER, "bloco"] == h3.cell_to_parent(CENTER, 6)
    assert got["renda_pc"].isna().all()                        # sem fontes complementares: colunas nulas

    com_extra = spark.sql(T.hex_contexto_sql("t_ponte", "t_censo", "3550308", "t_extra")).toPandas().set_index("h3")

    # Perfil censitário: contagens repartidas pelo mesmo peso; "X" (sigilo) conta como zero.
    spark.createDataFrame(pd.DataFrame([
        {"CD_setor": setor1, "V01006": "400", **{f"V010{n}": "0" for n in range(31, 42)}, "V01040": "80", "V01041": "X"},
        {"CD_setor": setor2, "V01006": "90", **{f"V010{n}": "0" for n in range(31, 42)}, "V01040": "9", "V01041": "9"},
    ])).createOrReplaceTempView("t_demo")
    spark.createDataFrame(pd.DataFrame([
        {"setor": setor1, "V00001": "160", "V00017": "20", "V00018": "20", "V00047": "120", "V00048": "0", "V00049": "40", "V00050": "0"},
        {"setor": setor2, "V00001": "30", "V00017": "X", "V00018": "6", "V00047": "30", "V00048": "0", "V00049": "0", "V00050": "0"},
    ])).createOrReplaceTempView("t_dom")
    perfil = spark.sql(T.hex_perfil_sql("t_ponte", "t_demo", "t_dom")).toPandas().set_index("h3")
    assert perfil.loc[CENTER, "pessoas"] == 300 and perfil.loc[CENTER, "idade_60_mais"] == 60       # 3/4 do setor 1
    assert perfil.loc[NEIGHBOR, "idade_60_mais"] == 20 + 18                                          # 1/4 do setor 1 + setor 2
    assert perfil.loc[CENTER, "dom_apartamento"] == 30 and perfil.loc[NEIGHBOR, "dom_1_2_moradores"] == 10 + 6
    assert perfil["pessoas"].sum() == 490 and perfil["dom_ocupados"].sum() == 190
    assert com_extra.loc[CENTER, "renda_pc"] == 4200 and pd.isna(com_extra.loc[NEIGHBOR, "renda_pc"])


def test_gold_em_sql_bate_com_a_referencia_em_numpy(spark):
    rows = [
        ("a", CENTER, "farmacia", "2015-03-10", False, "2015-03-10"),
        ("b", CENTER, "farmacia", "2014-01-05", True, "2016-06-20"),
        ("c", NEIGHBOR, "farmacia", "2016-02-01", False, "2016-02-01"),
        ("d", CENTER, "academia", "2016-02-01", False, "2016-02-01"),
        ("antigo", CENTER, "farmacia", "1995-07-01", False, "1995-07-01"),   # anterior ao início do histórico
        ("alvo", CENTER, "farmacia", "2018-05-15", False, "2018-05-15"),
        ("e", CENTER, "farmacia", "2018-05-20", False, "2018-05-20"),
        ("f", NEIGHBOR, "farmacia", "2019-01-10", True, "2019-09-10"),
        ("g", NEIGHBOR, "academia", "2021-08-03", True, "2022-11-30"),
    ]
    est = pd.DataFrame(rows, columns=["cnpj", "h3", "setor", "data_inicio_atividade", "encerrada", "data_situacao_cadastral"])
    for c in ("data_inicio_atividade", "data_situacao_cadastral"):
        est[c] = pd.to_datetime(est[c])
    disk = sorted(h3.grid_disk(CENTER, 3))
    ctx = pd.DataFrame({"h3": disk, "bloco": [h3.cell_to_parent(c, 6) for c in disk], "populacao": 5000.0,
                        "domicilios": 1500, "enderecos_nao_residenciais": 10, "cod_municipio": "3550308",
                        "renda_pc": 3000.0, "empregos": 100.0, "dist_estacao_km": 1.0,
                        "publico_alvo_pct": 28.0, "pib_pc": 90000.0, "salario_medio": 4000.0})

    # Caminho do produto: gold em SQL -> tensores -> features.
    sdf = est.assign(data_inicio_atividade=est["data_inicio_atividade"].dt.date,
                     data_situacao_cadastral=est["data_situacao_cadastral"].dt.date)
    spark.createDataFrame(sdf).createOrReplaceTempView("p_est")
    spark.createDataFrame(ctx).createOrReplaceTempView("p_ctx")
    as_of = f"DATE'{config.SNAPSHOT}-01'"
    painel = spark.sql(T.hex_setor_mes_sql("p_est", "p_ctx", config.HISTORY_START + "-01", as_of))
    painel.createOrReplaceTempView("p_painel")
    treino = spark.sql(T.treino_sql("p_est", "p_ctx", "p_painel", config.TRAIN_START + "-01", as_of)).toPandas()
    store = features.FeatureStore(features.panel_from_gold(painel.toPandas(), ctx))
    produto = features.training_set_from_gold(treino, store).set_index("cnpj")

    # Referência: painel montado direto dos eventos, em NumPy.
    ref_est = est.assign(situacao_cadastral=est["encerrada"].map({True: "BAIXADA", False: "ATIVA"}))
    ref_store = features.FeatureStore(features.build_panel(ref_est, ctx))
    referencia = features.build_training_set(ref_est, ref_store).set_index("cnpj")

    assert sorted(produto.index) == sorted(referencia.index) and len(produto) >= 6
    assert store.unavailable == features.PROFILE_FEATURES        # o perfil do Censo não faz parte deste contexto
    cols = [c for c in store.features if c != "setor_idx"] + ["mes_estado", "sobreviveu_24m"]
    pd.testing.assert_frame_equal(produto.loc[referencia.index, cols].astype(float), referencia[cols].astype(float),
                                  check_exact=False, rtol=1e-6)
    assert produto.loc["alvo", "conc_r0"] == 2      # "a" e "antigo"; "b" já encerrou e "e" é futuro
    assert produto.loc["alvo", "conc_r1"] == 3      # mais o vizinho "c"
    assert treino.loc[treino.cnpj == "alvo", "conc_r1"].iat[0] == 3     # a própria gold também traz o anel
    assert isinstance(treino["mes_estado"].iat[0], date)


def test_scd2_abre_versao_so_quando_algo_muda(spark, tmp_path):
    path = str(tmp_path / "scd2")
    cols = ["cnpj", "situacao_codigo", "cep", "_referencia"]
    snap = lambda ref, rows: spark.createDataFrame(pd.DataFrame([r + (ref,) for r in rows], columns=cols))  # noqa: E731

    s1 = scd2.apply_snapshot(spark, path, snap("2026-09", [("A", 2, "01000000"), ("B", 2, "02000000")]),
                             "2026-09", "cnpj", ["situacao_codigo", "cep"])
    s2 = scd2.apply_snapshot(spark, path, snap("2026-10", [("A", 2, "01000000"), ("B", 8, "02000000"), ("C", 2, "03000000")]),
                             "2026-10", "cnpj", ["situacao_codigo", "cep"])
    s3 = scd2.apply_snapshot(spark, path, snap("2026-11", [("A", 2, "09999999"), ("B", 8, "02000000"), ("C", 2, "03000000")]),
                             "2026-11", "cnpj", ["situacao_codigo", "cep"])
    assert (s1["novos"], s2["novos"], s2["alterados"], s3["novos"], s3["alterados"]) == (2, 1, 1, 0, 1)

    t = spark.read.format("delta").load(path).toPandas().sort_values(["cnpj", "__START_AT"]).reset_index(drop=True)
    got = [(r.cnpj, r.situacao_codigo, r.cep, r["__START_AT"], None if pd.isna(r["__END_AT"]) else r["__END_AT"])
           for _, r in t.iterrows()]
    assert got == [
        ("A", 2, "01000000", "2026-09", "2026-11"), ("A", 2, "09999999", "2026-11", None),   # mudou de endereço
        ("B", 2, "02000000", "2026-09", "2026-10"), ("B", 8, "02000000", "2026-10", None),   # deu baixa
        ("C", 2, "03000000", "2026-10", None),                                                 # surgiu depois
    ]
    assert (t["__END_AT"].isna()).sum() == 3            # uma versão vigente por estabelecimento
    with pytest.raises(ValueError, match="não é posterior"):
        scd2.apply_snapshot(spark, path, snap("2026-10", [("A", 2, "01000000")]), "2026-10", "cnpj", ["situacao_codigo"])


def _mini_landing(root, refs, cnaes=None):
    """Landing mínimo. `cnaes` troca o CNAE de alguns estabelecimentos (chave: cnpj_basico)."""
    lat, lon = h3.cell_to_latlng(CENTER)
    cnefe = pd.DataFrame({c: "" for c in synth.CNEFE_HEADER}, index=range(4))
    cnefe["COD_MUNICIPIO"], cnefe["COD_SETOR"], cnefe["CEP"] = "3550308", "355030800000001P", "00100000"
    cnefe["NUM_ENDERECO"], cnefe["COD_ESPECIE"], cnefe["NV_GEO_COORD"] = [10, 20, 30, 40], ["1", "1", "1", "6"], "1"
    cnefe["LATITUDE"], cnefe["LONGITUDE"] = lat, lon
    synth._write_csv(cnefe, root / "cnefe" / "cnefe.csv.gz", header=True)
    synth._write_csv(pd.DataFrame({"CD_SETOR": ["355030800000001"], "CD_MUN": ["3550308"], "v0001": [900]}),
                     root / "censo" / "basico" / "setores.csv.gz", header=True)
    for ref, rows in refs.items():
        df = pd.DataFrame({c: "" for c in synth.ESTAB_HEADER}, index=range(len(rows)))
        df["cnpj_basico"] = [r[0] for r in rows]
        df["cnpj_ordem"], df["cnpj_dv"], df["municipio"] = "0001", "00", "7107"
        df["cnae_fiscal_principal"] = [(cnaes or {}).get(r[0], "4771701") for r in rows]
        df["situacao_cadastral"] = [r[1] for r in rows]
        df["data_inicio_atividade"] = [r[2] for r in rows]
        df["data_situacao_cadastral"] = [r[3] for r in rows]
        df["cep"], df["numero"] = "00100000", [r[4] for r in rows]
        synth._write_csv(df, root / "cnpj" / "estabelecimentos" / f"ref={ref}" / "Estabelecimentos0.csv.gz", header=False)


def test_execucao_incremental_e_idempotente(spark, tmp_path):
    landing, lake_dir = tmp_path / "landing", tmp_path / "lake"
    set9 = [("00000001", "02", "20150110", "20150110", "10"), ("00000002", "02", "20160301", "20160301", "999"),
            ("00000003", "02", "20170505", "20170505", "10")]
    _mini_landing(landing, {"2026-09": set9})
    r1 = lake_run.run(landing, lake_dir, spark=spark)
    assert r1["referencias_novas"] == ["2026-09"] and r1["modo"] == "real"
    assert r1["silver"]["geocodificacao"] == {"exato": 2, "centroide_cep": 1}
    assert r1["silver"]["populacao"] == 900 and r1["gold"]["ultimo_mes"] == "2026-08-01"
    # só há estabelecimentos dos setores do estudo: as tabelas do comércio do entorno não são criadas
    assert r1["silver"]["comercio_geral"] is None and "segmento_linhas" not in r1["gold"]
    lake = lake_run.Lake(spark, lake_dir)
    n_bronze, n_scd2 = lake.read("bronze", "cnpj_estabelecimentos").count(), lake.read("silver", "estabelecimentos_scd2").count()

    r2 = lake_run.run(landing, lake_dir, spark=spark)               # nada novo: nada muda
    assert r2["referencias_novas"] == [] and r2["silver"]["scd2"] == []
    assert lake.read("bronze", "cnpj_estabelecimentos").count() == n_bronze
    assert lake.read("silver", "estabelecimentos_scd2").count() == n_scd2

    set10 = [set9[0], ("00000002", "08", "20160301", "20260915", "999"), set9[2],      # o 2 deu baixa
             ("00000004", "02", "20260920", "20260920", "20")]                          # o 4 abriu
    _mini_landing(landing, {"2026-10": set10})
    r3 = lake_run.run(landing, lake_dir, spark=spark)
    assert r3["referencias_novas"] == ["2026-10"]
    assert r3["silver"]["scd2"] == [{"referencia": "2026-10", "novos": 1, "alterados": 1}]
    assert lake.read("bronze", "cnpj_estabelecimentos").count() == n_bronze + 4
    scd = lake.read("silver", "estabelecimentos_scd2").toPandas()
    assert len(scd) == n_scd2 + 2 and scd["__END_AT"].isna().sum() == 4
    atual = lake.read("silver", "estabelecimentos").toPandas().set_index("cnpj")
    assert bool(atual.loc["00000002000100", "encerrada"]) and atual.loc["00000002000100", "situacao_cadastral"] == "BAIXADA"
    ativos = lake.read("gold", "hex_setor_mes").where("mes = DATE'2026-09-01'").toPandas()
    assert ativos["conc_r0"].iat[0] == 3            # 1 e 3 seguem; 4 abriu em setembro; 2 encerrou em setembro
    saved = json.loads((lake_dir / "_relatorio.json").read_text())
    assert saved["data_de_corte"] == "2026-10-01" and any(q["regra"] == "geocodificado" for q in saved["qualidade"])


# ------------------------------------------------------------------ recorte estadual
def test_recorte_estadual_classifica_pelo_cnae(spark):
    rules = [{"key": "farmacia", "cnae": "4771701"}, {"key": "pet_shop", "cnae": "4789004"}]
    df = T.clean_estabelecimentos(_bronze_estab(spark, [
        {"cnpj_basico": "00000001", "cnae_fiscal_principal": "4771701", "uf": "SP"},
        {"cnpj_basico": "00000002", "cnae_fiscal_principal": "4789004", "uf": "SP"},
        {"cnpj_basico": "00000003", "cnae_fiscal_principal": "4771701", "uf": "RJ"},
        {"cnpj_basico": "00000004", "cnae_fiscal_principal": "5611201", "uf": "SP"},
    ]), None, rules, "SP").toPandas().set_index("cnpj").sort_index()
    # sem município, o recorte é a UF; só entram os CNAEs das regras
    assert df["setor"].to_dict() == {"00000001000100": "farmacia", "00000002000100": "pet_shop"}


def test_prefixo_do_cep_e_o_terceiro_nivel_da_geocodificacao(spark):
    lat, lon = h3.cell_to_latlng(CENTER)
    cnefe = spark.createDataFrame(pd.DataFrame([
        {"COD_MUNICIPIO": "3509502", "CEP": "13010100", "NUM_ENDERECO": "10", "LATITUDE": str(lat), "LONGITUDE": str(lon), "NV_GEO_COORD": "1"},
        {"COD_MUNICIPIO": "3509502", "CEP": "13010200", "NUM_ENDERECO": "20", "LATITUDE": str(lat), "LONGITUDE": str(lon), "NV_GEO_COORD": "1"},
    ]))
    atual = T.clean_estabelecimentos(_bronze_estab(spark, [
        {"cnpj_basico": "00000001", "cep": "13010100", "numero": "10", "uf": "SP"},     # exato
        {"cnpj_basico": "00000002", "cep": "13010999", "numero": "5", "uf": "SP"},      # CEP novo, mesmo prefixo 13010
        {"cnpj_basico": "00000003", "cep": "19999000", "numero": "5", "uf": "SP"},      # prefixo desconhecido
    ]), None, None, "SP")
    out = T.geocode_estabelecimentos(atual, T.cnefe_pontos(cnefe), T.cep_centroide(cnefe), 8,
                                     T.cep_centroide(cnefe, digitos=5)).toPandas().set_index("cnpj").sort_index()
    assert out["geocode_qualidade"].tolist() == ["exato", "centroide_cep5", "nao_geocodificado"]
    assert out["h3"].tolist()[:2] == [CENTER, CENTER]


def test_hexagono_herda_a_renda_do_municipio_e_painel_ignora_vazios(spark):
    a_lat, a_lon = h3.cell_to_latlng(CENTER)
    far = h3.latlng_to_cell(-22.9, -47.06, 8)                       # outro município
    f_lat, f_lon = h3.cell_to_latlng(far)
    addr = lambda mun, setor, lat, lon, n: [{"COD_MUNICIPIO": mun, "COD_SETOR": setor + "P", "LATITUDE": str(lat),   # noqa: E731
                                             "LONGITUDE": str(lon), "NV_GEO_COORD": "1", "COD_ESPECIE": "1"}] * n
    spark.createDataFrame(pd.DataFrame(addr("3550308", "355030800000001", a_lat, a_lon, 4)
                                       + addr("3509502", "350950200000001", f_lat, f_lon, 2))).createOrReplaceTempView("m_cnefe")
    spark.createDataFrame(pd.DataFrame([
        {"CD_SETOR": "355030800000001", "CD_MUN": "3550308", "v0001": "1200"},
        {"CD_SETOR": "350950200000001", "CD_MUN": "3509502", "v0001": "80"},
    ])).createOrReplaceTempView("m_censo")
    spark.createDataFrame(pd.DataFrame([
        {"cod_municipio": "3550308", "renda_media_pc": "2713.36", "publico_alvo_pct": "28.75", "pib_pc": "93156.2", "salario_medio": "4775.9"},
        {"cod_municipio": "3509502", "renda_media_pc": "2678.6", "publico_alvo_pct": "31.3", "pib_pc": "80741.5", "salario_medio": "4209.9"},
    ])).createOrReplaceTempView("m_mun")
    spark.sql(T.setor_hex_sql("m_cnefe", None, 8)).createOrReplaceTempView("m_ponte")
    ctx = spark.sql(T.hex_contexto_sql("m_ponte", "m_censo", None, None, "m_mun"))
    got = ctx.toPandas().set_index("h3")
    assert got.loc[CENTER, "cod_municipio"] == "3550308" and got.loc[far, "cod_municipio"] == "3509502"
    assert got.loc[CENTER, "renda_pc"] == pytest.approx(2713.36) and got.loc[far, "publico_alvo_pct"] == pytest.approx(31.3)
    assert got["populacao"].tolist() == [1200, 80] or sorted(got["populacao"]) == [80, 1200]
    assert got["empregos"].isna().all()

    # Painel com corte de população: o hexágono de 80 habitantes só entra se tiver estabelecimento.
    ctx.createOrReplaceTempView("m_ctx")
    est = pd.DataFrame([("a", CENTER, "farmacia", date(2020, 1, 10), False, date(2020, 1, 10))],
                       columns=["cnpj", "h3", "setor", "data_inicio_atividade", "encerrada", "data_situacao_cadastral"])
    spark.createDataFrame(est).createOrReplaceTempView("m_est")
    cells = lambda min_pop: {r[0] for r in spark.sql(   # noqa: E731
        T.hex_setor_mes_sql("m_est", "m_ctx", "2019-01-01", "DATE'2021-01-01'", min_pop)).select("h3").distinct().collect()}
    assert cells(0) == {CENTER, far} and cells(300) == {CENTER}
    spark.createDataFrame(est.assign(h3=far)).createOrReplaceTempView("m_est")
    assert cells(300) == {CENTER, far}


# ------------------------------------------------------------------ comércio do entorno
def test_segmentos_em_sincronia_com_a_config():
    # a regra CNAE -> segmento mora em transforms.py; a ordem dos tensores, em config.py
    assert T.SEGMENTO_KEYS == config.SEGMENT_KEYS
    prefixos = [p for ps in T.SEGMENTOS.values() for p in ps]
    assert len(prefixos) == len(set(prefixos))


def test_comercio_geral_classifica_qualquer_cnae_e_localiza_pelo_cep(spark):
    lat, lon = h3.cell_to_latlng(CENTER)
    cnefe = spark.createDataFrame(pd.DataFrame([
        {"COD_MUNICIPIO": "3550308", "CEP": "01310100", "NUM_ENDERECO": "100", "LATITUDE": str(lat),
         "LONGITUDE": str(lon), "NV_GEO_COORD": "1"}]))
    bronze = _bronze_estab(spark, [
        {"cnpj_basico": "00000001", "cnae_fiscal_principal": "4711302"},     # supermercado: grupo 471
        {"cnpj_basico": "00000002", "cnae_fiscal_principal": "4781400"},     # vestuário: resto da divisão 47
        {"cnpj_basico": "00000003", "cnae_fiscal_principal": "5611201", "situacao_cadastral": "08",
         "data_situacao_cadastral": "20210315"},                             # restaurante baixado
        {"cnpj_basico": "00000004", "cnae_fiscal_principal": "9602501", "situacao_cadastral": "04"},   # inapto
        {"cnpj_basico": "00000005", "cnae_fiscal_principal": "6201501", "cep": "09999999"},   # CEP fora do CNEFE
        {"cnpj_basico": "00000006", "cnae_fiscal_principal": "0111301"},     # agricultura: nenhum prefixo
        {"cnpj_basico": "00000007", "cnae_fiscal_principal": "4771701", "situacao_cadastral": "01"},   # nula
        {"cnpj_basico": "00000008", "cnae_fiscal_principal": "4771701", "municipio": "6001"},
    ])
    got = T.comercio_geral(bronze, T.cep_centroide(cnefe, "3550308"), 8, "7107").toPandas()
    got = got.set_index(got["cnpj"].str[:8]).sort_index()

    assert list(got.index) == [f"0000000{i}" for i in range(1, 7)]       # nula e outro município ficam fora
    assert got["segmento"].tolist() == ["varejo_alimentar", "varejo_outros", "alimentacao", "beleza_pessoais",
                                        "escritorios", "outros"]
    assert got["setor"].tolist()[2] == "restaurante" and got["setor"].isna().sum() == 5
    assert got["encerrada"].tolist() == [False, False, True, True, False, False]
    assert got["h3"].tolist()[:4] == [CENTER] * 4 and pd.isna(got.loc["00000005", "h3"])


def test_eventos_por_segmento_sao_esparsos_e_guardam_idade_e_desfecho(spark):
    rows = [   # cnpj, segmento, abertura, encerrada, data da situação
        ("antigo", "saude", "1995-07-10", False, "2005-11-03"),          # anterior ao histórico, ativo
        ("durou", "saude", "2015-03-10", True, "2019-06-20"),            # encerrou depois de 24 meses
        ("breve", "saude", "2015-03-25", True, "2016-01-05"),            # encerrou antes de 24 meses
        ("outro", "educacao", "2015-03-02", False, "2015-03-02"),
        ("futuro", "saude", "2021-02-01", False, "2021-02-01"),          # depois da data de corte
        ("sem_h3", "saude", "2015-03-10", False, "2015-03-10"),
    ]
    df = pd.DataFrame(rows, columns=["cnpj", "segmento", "data_inicio_atividade", "encerrada",
                                     "data_situacao_cadastral"])
    for c in ("data_inicio_atividade", "data_situacao_cadastral"):
        df[c] = pd.to_datetime(df[c]).dt.date
    df["h3"] = [CENTER] * 5 + [None]
    spark.createDataFrame(df).createOrReplaceTempView("c_geral")
    got = spark.sql(T.hex_segmento_mes_sql("c_geral", "2000-01-01", "DATE'2021-01-01'")).toPandas()
    got["mes"] = pd.to_datetime(got["mes"]).dt.strftime("%Y-%m")
    by = got.set_index(["segmento", "mes"]).sort_index()

    assert len(got) == 5 and set(got["h3"]) == {CENTER}                  # só os meses com evento; sem h3 fica fora
    # quem abriu antes do histórico cai no primeiro mês, mas guarda o mês real de nascimento (54 meses antes)
    assert by.loc[("saude", "2000-01"), ["aberturas", "nascimento_aberturas"]].tolist() == [1, -54]
    marco = by.loc[("saude", "2015-03")]
    assert marco["aberturas"] == 2 and marco["nascimento_aberturas"] == 2 * 182
    assert marco["aberturas_falharam_24m"] == 1                          # só "breve"; o desfecho fica no mês da abertura
    assert by.loc[("saude", "2016-01"), ["baixas", "nascimento_baixas"]].tolist() == [1, 182]
    assert by.loc[("saude", "2019-06"), "baixas"] == 1 and by.loc[("educacao", "2015-03"), "aberturas"] == 1
    assert ("saude", "2021-02") not in by.index


def test_comercio_do_entorno_so_e_gravado_quando_ha_outras_atividades(spark, tmp_path):
    landing, lake_dir = tmp_path / "landing", tmp_path / "lake"
    rows = [("00000001", "02", "20150110", "20150110", "10"), ("00000002", "08", "20160301", "20170105", "10"),
            ("00000003", "02", "20170505", "20170505", "999"), ("00000004", "02", "20180101", "20180101", "10")]
    _mini_landing(landing, {"2026-09": rows}, cnaes={"00000002": "4781400", "00000003": "8630503"})
    r = lake_run.run(landing, lake_dir, spark=spark)

    assert r["silver"]["por_setor"] == {"farmacia": 2}                   # o painel dos setores não muda
    assert r["silver"]["comercio_geral"] == {"referencia": "2026-09", "estabelecimentos": 4, "geocodificados": 4,
                                             "dos_setores_do_estudo": 2, "segmentos": 2}
    lake = lake_run.Lake(spark, lake_dir)
    eventos = lake.read("gold", "hex_segmento_mes").toPandas()
    assert r["gold"]["segmento_linhas"] == len(eventos) == 5             # 4 aberturas e 1 encerramento, meses distintos
    assert eventos["aberturas"].sum() == 4 and eventos["baixas"].sum() == 1
    assert eventos.groupby("segmento")["aberturas"].sum().to_dict() == {"saude": 1, "varejo_outros": 3}
    assert eventos["aberturas_falharam_24m"].sum() == 1                  # o 2 encerrou 10 meses depois de abrir
