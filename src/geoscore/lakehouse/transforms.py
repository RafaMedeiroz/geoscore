"""Lógica das camadas silver e gold em PySpark puro.

Funções que recebem DataFrames (ou devolvem SQL) e não dependem de onde rodam. Hoje são
executadas pelo lakehouse local (`geoscore.lakehouse.run`, Spark + Delta Lake na máquina);
em produção, as mesmas funções seriam embrulhadas pelos decoradores do Lakeflow no Databricks
(ver a pasta databricks/).

As três funções de H3 usadas no SQL (`h3_longlatash3string`, `h3_toparent`,
`h3_kringdistances`) têm o nome e a assinatura das nativas do Databricks. No Spark local elas
são registradas como UDFs em `geoscore.lakehouse.session`.
"""
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

# Layout oficial do arquivo ESTABELECIMENTOS da Receita: 30 colunas, sem cabeçalho.
ESTAB_COLS = [
    "cnpj_basico", "cnpj_ordem", "cnpj_dv", "identificador_matriz_filial", "nome_fantasia",
    "situacao_cadastral", "data_situacao_cadastral", "motivo_situacao_cadastral",
    "nome_cidade_exterior", "pais", "data_inicio_atividade", "cnae_fiscal_principal",
    "cnae_fiscal_secundaria", "tipo_logradouro", "logradouro", "numero", "complemento", "bairro",
    "cep", "uf", "municipio", "ddd_1", "telefone_1", "ddd_2", "telefone_2", "ddd_fax", "fax",
    "correio_eletronico", "situacao_especial", "data_situacao_especial",
]
ESTAB_SCHEMA = StructType([StructField(c, StringType()) for c in ESTAB_COLS])
# Colunas que o produto não usa ficam fora da bronze (a ingestão já grava as de contato em branco).
ESTAB_DROP = ["nome_fantasia", "ddd_1", "telefone_1", "ddd_2", "telefone_2", "ddd_fax", "fax",
              "correio_eletronico", "complemento"]

# Contrato do landing gravado por geoscore.ingest: UTF-8, ";" e todos os campos entre aspas.
CSV_OPTIONS = {"sep": ";", "quote": '"', "escape": '"', "encoding": "UTF-8"}

# CNAE -> setor do produto. Manter em sincronia com src/geoscore/config.py.
SETORES = {
    "4771701": "farmacia", "5611201": "restaurante", "5611203": "cafe_lanchonete",
    "9313100": "academia", "4789004": "pet_shop", "4712100": "minimercado",
}

# Situação cadastral na Receita: 1 nula, 2 ativa, 3 suspensa, 4 inapta, 8 baixada.
SITUACAO = {1: "NULA", 2: "ATIVA", 3: "SUSPENSA", 4: "INAPTA", 8: "BAIXADA"}
# DECISÃO A REVISAR COM DADO REAL: inapta (omissa de declarações) conta como encerrada.
# Na amostra de São Paulo, 20% dos registros são inaptos; tratá-los como ativos deixaria a
# sobrevivência otimista demais. A data do encerramento é a data da situação cadastral.
SITUACOES_ENCERRADAS = (4, 8)

# Segmentos do comércio do ENTORNO, pelo prefixo do CNAE (grupo de 3 dígitos antes da divisão de 2).
# Servem para descrever o que existe em volta de um ponto além dos setores do estudo: o que não
# casa com nenhum prefixo vira "outros".
SEGMENTOS = {
    "varejo_alimentar": ["471", "472"],
    "varejo_outros": ["47"],
    "atacado_veiculos": ["45", "46"],
    "alimentacao": ["56"],
    "saude": ["86", "87", "88"],
    "educacao": ["85"],
    "beleza_pessoais": ["96"],
    "lazer_esporte": ["90", "91", "92", "93"],
    "escritorios": ["62", "63", "64", "65", "66", "68", "69", "70", "71", "72", "73", "74", "75", "77", "78",
                    "79", "80", "81", "82"],
    "industria": [str(d) for d in range(10, 34)],
    "construcao": ["41", "42", "43"],
    "transporte": ["49", "50", "51", "52", "53"],
}
SEGMENTO_OUTROS = "outros"
SEGMENTO_KEYS = [*SEGMENTOS, SEGMENTO_OUTROS]


def with_ingest_metadata(df: DataFrame) -> DataFrame:
    """Arquivo de origem e mês de referência (lido da pasta `ref=AAAA-MM`)."""
    return (
        df.withColumn("_arquivo", F.col("_metadata.file_path"))
          .withColumn("_referencia", F.regexp_extract(F.col("_metadata.file_path"), r"ref=(\d{4}-\d{2})", 1))
          .withColumn("_ingerido_em", F.current_timestamp())
    )


def default_rules() -> list[dict]:
    """Um setor por CNAE, na ordem de SETORES."""
    return [{"key": key, "cnae": cnae} for cnae, key in SETORES.items()]


def _recorte(municipio_tom: str | None, uf: str | None) -> Column:
    """Filtro geográfico: o município (código da Receita) ou, sem ele, a UF."""
    return F.col("municipio").isin(municipio_tom) if municipio_tom else F.col("uf").isin(uf)


def _setor(rules: list[dict]) -> Column:
    """Setor do estudo pelo CNAE principal; nulo para os demais."""
    setor = F.lit(None).cast("string")
    for rule in reversed(rules):
        setor = F.when(F.col("cnae_fiscal_principal") == rule["cnae"], F.lit(rule["key"])).otherwise(setor)
    return setor


def clean_estabelecimentos(bronze: DataFrame, municipio_tom: str | None = None, rules: list[dict] | None = None,
                           uf: str | None = None) -> DataFrame:
    """Tipagem e normalização dos estabelecimentos dos setores do estudo.

    `rules` define os setores: cada regra liga uma chave de setor a um CNAE principal.
    O recorte geográfico é o município (`municipio_tom`) ou, sem ele, a UF.
    """
    rules = rules or default_rules()
    _map = lambda d: F.create_map(*[F.lit(x) for kv in d.items() for x in kv])   # noqa: E731
    codigo = F.col("situacao_cadastral").cast("int")
    return (
        bronze.where(_recorte(municipio_tom, uf)).withColumn("setor", _setor(rules)).where(F.col("setor").isNotNull())
        .select(
            F.concat("cnpj_basico", "cnpj_ordem", "cnpj_dv").alias("cnpj"),
            "cnae_fiscal_principal",
            "setor",
            F.to_date("data_inicio_atividade", "yyyyMMdd").alias("data_inicio_atividade"),
            codigo.alias("situacao_codigo"),
            _map(SITUACAO)[codigo].alias("situacao_cadastral"),
            F.to_date("data_situacao_cadastral", "yyyyMMdd").alias("data_situacao_cadastral"),
            codigo.isin(*SITUACOES_ENCERRADAS).alias("encerrada"),
            F.regexp_replace("cep", r"\D", "").alias("cep"),
            # "1.330" é mil trezentos e trinta; "225 A" e "27-A" ficam com o número; "S/N" vira nulo.
            F.regexp_extract(F.regexp_replace("numero", r"\.", ""), r"^\s*(\d+)", 1).cast("int").alias("numero"),
            "_referencia",
        )
    )


def _cnefe_local(bronze_cnefe: DataFrame, municipio_ibge: str | None) -> DataFrame:
    return bronze_cnefe.where(F.col("COD_MUNICIPIO") == municipio_ibge) if municipio_ibge else bronze_cnefe


def cnefe_pontos(bronze_cnefe: DataFrame, municipio_ibge: str | None = None) -> DataFrame:
    """Um ponto por (CEP, número). Só coordenadas no nível do endereço.

    NV_GEO_COORD no CNEFE 2022: 1 a 3 são coordenadas do próprio endereço (original, ajustada
    ou estimada); 4 é face de quadra; 5 e 6 são localidade e setor. Conferir no dicionário do
    IBGE antes de mexer neste corte.
    """
    return (
        _cnefe_local(bronze_cnefe, municipio_ibge).where(F.col("NV_GEO_COORD").cast("int") <= 3)
        .select(
            F.lpad(F.regexp_replace("CEP", r"\D", ""), 8, "0").alias("cep"),
            F.col("NUM_ENDERECO").cast("int").alias("numero"),
            F.col("LATITUDE").cast("double").alias("lat"),
            F.col("LONGITUDE").cast("double").alias("lon"),
        )
        .where("numero > 0 AND lat BETWEEN -34 AND 6 AND lon BETWEEN -74 AND -28")
        .groupBy("cep", "numero")
        .agg(F.avg("lat").alias("lat"), F.avg("lon").alias("lon"), F.count("*").alias("n_enderecos"))
    )


def cep_centroide(bronze_cnefe: DataFrame, municipio_ibge: str | None = None, digitos: int = 8) -> DataFrame:
    """Centroide robusto (mediana) de cada CEP: plano B quando o número não casa.

    Com `digitos=5` agrupa pelo prefixo do CEP (a área de um bairro), plano C para CEPs que
    não constam no CNEFE, comuns em logradouros criados depois do Censo.
    """
    return (
        _cnefe_local(bronze_cnefe, municipio_ibge).where(F.col("NV_GEO_COORD").cast("int") <= 4)
        .select(
            F.substring(F.lpad(F.regexp_replace("CEP", r"\D", ""), 8, "0"), 1, digitos).alias("cep"),
            F.col("LATITUDE").cast("double").alias("lat"),
            F.col("LONGITUDE").cast("double").alias("lon"),
        )
        .groupBy("cep")
        .agg(F.percentile_approx("lat", 0.5).alias("lat"), F.percentile_approx("lon", 0.5).alias("lon"),
             F.count("*").alias("n_enderecos"))
    )


def geocode_estabelecimentos(atual: DataFrame, pontos: DataFrame, centroides: DataFrame, h3_res: int,
                             prefixos: DataFrame | None = None) -> DataFrame:
    """Endereço -> coordenada -> hexágono.

    Tenta (CEP, número) exato, cai para o centroide do CEP e, se `prefixos` for dado, para o
    centroide do prefixo de 5 dígitos. A coluna `geocode_qualidade` diz qual nível foi usado.
    """
    e, p, c = atual.alias("e"), pontos.alias("p"), centroides.alias("c")
    df = (e.join(p, (F.col("e.cep") == F.col("p.cep")) & (F.col("e.numero") == F.col("p.numero")), "left")
           .join(c, F.col("e.cep") == F.col("c.cep"), "left"))
    lat, lon = ["p.lat", "c.lat"], ["p.lon", "c.lon"]
    qualidade = F.when(F.col("p.lat").isNotNull(), "exato").when(F.col("c.lat").isNotNull(), "centroide_cep")
    if prefixos is not None:
        x = prefixos.alias("x")
        df = df.join(x, F.substring(F.col("e.cep"), 1, 5) == F.col("x.cep"), "left")
        lat, lon = lat + ["x.lat"], lon + ["x.lon"]
        qualidade = qualidade.when(F.col("x.lat").isNotNull(), "centroide_cep5")
    return df.select(
        "e.cnpj", "e.cnae_fiscal_principal", "e.setor", "e.data_inicio_atividade",
        "e.situacao_codigo", "e.situacao_cadastral", "e.data_situacao_cadastral", "e.encerrada",
        F.coalesce(*lat).alias("lat"), F.coalesce(*lon).alias("lon"),
        F.expr(f"h3_longlatash3string(coalesce({', '.join(lon)}), coalesce({', '.join(lat)}), {h3_res})")
         .alias("h3"),
        qualidade.otherwise("nao_geocodificado").alias("geocode_qualidade"),
    )


def comercio_geral(bronze: DataFrame, centroides: DataFrame, h3_res: int, municipio_tom: str | None = None,
                   rules: list[dict] | None = None, uf: str | None = None) -> DataFrame:
    """Todo estabelecimento do recorte, de QUALQUER atividade, com segmento e hexágono.

    É a fonte das features de entorno (composição, densidade, idade e rotatividade do comércio
    vizinho). Duas simplificações em relação a `silver.estabelecimentos`, as duas de propósito:

    - a localização é o centroide do CEP, sem tentar o número. Na capital um CEP é um trecho de
      rua, e essas features são somas no entorno (anel 1, cerca de 5 km²), onde alguns metros
      não mudam o resultado. Em troca, o H3 é calculado uma vez por CEP e não por estabelecimento;
    - sai do retrato mais recente da bronze, sem histórico SCD2: abertura e encerramento já
      trazem a data, e é com elas que o painel mensal é reconstruído.

    `setor` vem preenchido quando o CNAE é um dos setores do estudo, e nulo nos demais.
    """
    rules = rules or default_rules()
    codigo = F.col("situacao_cadastral").cast("int")
    prefixo = lambda n: F.substring("cnae_fiscal_principal", 1, n)   # noqa: E731
    segmento = F.lit(SEGMENTO_OUTROS)
    for digitos in (2, 3):          # o grupo de 3 dígitos prevalece sobre a divisão de 2
        for key, prefixos in SEGMENTOS.items():
            alvo = [p for p in prefixos if len(p) == digitos]
            if alvo:
                segmento = F.when(prefixo(digitos).isin(*alvo), F.lit(key)).otherwise(segmento)
    cep = centroides.select(
        F.col("cep").alias("_cep"),
        F.expr(f"h3_longlatash3string(lon, lat, {h3_res})").alias("h3"))
    return (
        bronze.where(_recorte(municipio_tom, uf)).where(codigo.isin(2, 3, 4, 8))
        .select(
            F.concat("cnpj_basico", "cnpj_ordem", "cnpj_dv").alias("cnpj"),
            segmento.alias("segmento"),
            _setor(rules).alias("setor"),
            F.to_date("data_inicio_atividade", "yyyyMMdd").alias("data_inicio_atividade"),
            codigo.isin(*SITUACOES_ENCERRADAS).alias("encerrada"),
            F.to_date("data_situacao_cadastral", "yyyyMMdd").alias("data_situacao_cadastral"),
            F.regexp_replace("cep", r"\D", "").alias("cep"),
        )
        .where(F.col("data_inicio_atividade").isNotNull())
        .join(F.broadcast(cep), F.col("cep") == F.col("_cep"), "left").drop("_cep")
    )


def setor_hex_sql(cnefe: str, municipio_ibge: str | None, h3_res: int) -> str:
    """Ponte entre setor censitário e hexágono: quanto de cada setor cai em cada hexágono.

    O peso é a parcela dos DOMICÍLIOS do setor (pelo CNEFE) que está no hexágono. É com ele que
    qualquer contagem do Censo por setor (pessoas, faixas etárias, tipos de domicílio) é levada
    para a grade H3: alocação dasimétrica, mais fiel do que repartir por área e sem precisar da
    malha de polígonos.
    """
    local = f"COD_MUNICIPIO = '{municipio_ibge}'" if municipio_ibge else "COD_MUNICIPIO IS NOT NULL"
    return f"""
    WITH enderecos AS (
      SELECT substring(COD_SETOR, 1, 15) AS cd_setor,          -- o CNEFE acrescenta uma letra ao código
             COD_MUNICIPIO AS cod_municipio,
             h3_longlatash3string(CAST(LONGITUDE AS DOUBLE), CAST(LATITUDE AS DOUBLE), {h3_res}) AS h3,
             CAST(COD_ESPECIE AS INT) AS especie
      FROM {cnefe}
      WHERE {local} AND CAST(NV_GEO_COORD AS INT) <= 4
    ),
    por_setor_hex AS (
      SELECT cd_setor, h3, any_value(cod_municipio) AS cod_municipio, count(*) AS enderecos,
             count_if(especie IN (1, 2)) AS domicilios,                -- particulares e coletivos
             count_if(especie IN (4, 5, 6, 8)) AS nao_residenciais     -- ensino, saúde, outras finalidades, religioso
      FROM enderecos GROUP BY cd_setor, h3
    )
    SELECT *, domicilios / nullif(sum(domicilios) OVER (PARTITION BY cd_setor), 0) AS peso
    FROM por_setor_hex
    """


def hex_contexto_sql(setor_hex: str, censo: str, municipio_ibge: str | None, extra: str | None = None,
                     municipios: str | None = None) -> str:
    """População do Censo levada dos setores censitários para os hexágonos, mais o contexto de renda.

    Os endereços não residenciais dão uma medida de atividade comercial. Fontes opcionais:
    - `municipios`: indicadores do IBGE por município (renda domiciliar per capita do Censo 2022,
      parcela de moradores acima de 2 salários mínimos, PIB per capita, salário médio formal).
      Todo hexágono herda os valores do seu município. É renda REAL, mas sem variação dentro da
      cidade: os agregados por setor censitário do Censo 2022 não trazem rendimento.
    - `extra`: tabela por hexágono com renda, empregos e distância à estação. Só existe no landing
      sintético; quando presente, sua renda prevalece sobre a do município.
    """
    local_censo = f"CD_MUN = '{municipio_ibge}'" if municipio_ibge else "CD_MUN IS NOT NULL"
    nulo = "CAST(NULL AS DOUBLE)"
    renda = [c for c in (("x.renda_pc" if extra else None), ("m.renda_media_pc" if municipios else None)) if c]
    cols = [
        f"{'coalesce(' + ', '.join(renda) + ')' if renda else nulo} AS renda_pc",
        f"{'x.empregos' if extra else nulo} AS empregos",
        f"{'x.dist_estacao_km' if extra else nulo} AS dist_estacao_km",
        f"{'m.publico_alvo_pct' if municipios else nulo} AS publico_alvo_pct",
        f"{'m.pib_pc' if municipios else nulo} AS pib_pc",
        f"{'m.salario_medio' if municipios else nulo} AS salario_medio",
    ]
    joins = ""
    if extra:
        joins += f"""LEFT JOIN (SELECT h3, CAST(renda_pc AS DOUBLE) AS renda_pc, CAST(empregos AS DOUBLE) AS empregos,
                           CAST(dist_estacao_km AS DOUBLE) AS dist_estacao_km FROM {extra}) x ON x.h3 = a.h3\n    """
    if municipios:
        joins += f"""LEFT JOIN (SELECT cod_municipio, CAST(renda_media_pc AS DOUBLE) AS renda_media_pc,
                           CAST(publico_alvo_pct AS DOUBLE) AS publico_alvo_pct, CAST(pib_pc AS DOUBLE) AS pib_pc,
                           CAST(salario_medio AS DOUBLE) AS salario_medio FROM {municipios}) m
               ON m.cod_municipio = a.cod_municipio"""
    return f"""
    WITH censo AS (
      SELECT CD_SETOR AS cd_setor, CAST(v0001 AS DOUBLE) AS pessoas
      FROM {censo} WHERE {local_censo}
    ),
    alocado AS (
      SELECT p.h3,
             max_by(p.cod_municipio, p.enderecos) AS cod_municipio,   -- município com mais endereços no hexágono
             round(sum(coalesce(c.pessoas * p.peso, 0))) AS populacao,
             sum(p.domicilios) AS domicilios,
             sum(p.nao_residenciais) AS enderecos_nao_residenciais,
             count_if(c.cd_setor IS NULL) AS setores_sem_censo
      FROM {setor_hex} p LEFT JOIN censo c ON c.cd_setor = p.cd_setor
      GROUP BY p.h3
    )
    SELECT a.h3, h3_toparent(a.h3, 6) AS bloco, a.cod_municipio, a.populacao, a.domicilios,
           a.enderecos_nao_residenciais, a.setores_sem_censo, {', '.join(cols)}
    FROM alocado a
    {joins}
    """


# Perfil censitário: contagens do Censo 2022 por setor, levadas aos hexágonos pelo mesmo peso da população.
# Valores "X" (sigilo estatístico em setores muito pequenos) viram nulo e contam como zero.
PERFIL_DEMOGRAFIA = {
    "pessoas": ["V01006"],
    "idade_0_14": ["V01031", "V01032", "V01033"],
    "idade_15_29": ["V01034", "V01035", "V01036"],
    "idade_30_59": ["V01037", "V01038", "V01039"],
    "idade_60_mais": ["V01040", "V01041"],
}
PERFIL_DOMICILIO = {
    "dom_ocupados": ["V00001"],
    "dom_1_2_moradores": ["V00017", "V00018"],
    "dom_casa": ["V00047"],
    "dom_condominio": ["V00048"],          # casa de vila ou em condomínio
    "dom_apartamento": ["V00049"],
    "dom_cortico": ["V00050"],
}


def hex_perfil_sql(setor_hex: str, demografia: str, domicilio: str) -> str:
    """Perfil dos moradores e dos domicílios por hexágono, em CONTAGENS.

    As proporções (parcela de idosos, de apartamentos) são calculadas depois, sobre o entorno,
    somando as contagens dos hexágonos vizinhos: somar contagens e dividir é correto; tirar a
    média de proporções não seria.
    """
    soma = lambda cols: " + ".join(f"coalesce(try_cast({c} AS DOUBLE), 0)" for c in cols)   # noqa: E731
    d_cols = ", ".join(f"{soma(v)} AS {k}" for k, v in PERFIL_DEMOGRAFIA.items())
    m_cols = ", ".join(f"{soma(v)} AS {k}" for k, v in PERFIL_DOMICILIO.items())
    agg = ", ".join(f"round(sum(coalesce({'d' if k in PERFIL_DEMOGRAFIA else 'm'}.{k}, 0) * p.peso), 2) AS {k}"
                    for k in list(PERFIL_DEMOGRAFIA) + list(PERFIL_DOMICILIO))
    return f"""
    WITH d AS (SELECT CD_setor AS cd_setor, {d_cols} FROM {demografia}),
         m AS (SELECT setor AS cd_setor, {m_cols} FROM {domicilio})
    SELECT p.h3, {agg}
    FROM {setor_hex} p
    LEFT JOIN d ON d.cd_setor = p.cd_setor
    LEFT JOIN m ON m.cd_setor = p.cd_setor
    WHERE p.peso IS NOT NULL
    GROUP BY p.h3
    """


def hex_setor_mes_sql(estabelecimentos: str, contexto: str, history_start: str, as_of: str = "current_date()",
                      min_pop: int = 0) -> str:
    """Painel mensal por hexágono e setor: ativos, aberturas e encerramentos, com anéis 0 a 2.

    Equivalente em SQL do painel NumPy de src/geoscore/features.py (mesmos nomes de coluna).
    Eventos anteriores ao início do histórico são acumulados no primeiro mês, para que um
    negócio aberto em 1990 e ainda ativo conte como concorrente em todos os meses.

    `min_pop` tira do painel os hexágonos quase vazios (na escala de um estado são a maioria),
    mantendo sempre os que têm algum estabelecimento.
    """
    return f"""
    WITH base AS (
      SELECT h3 FROM {contexto} WHERE populacao >= {min_pop}
      UNION
      SELECT DISTINCT h3 FROM {estabelecimentos}
    ),
    meses AS (
      SELECT explode(sequence(DATE'{history_start}', trunc(add_months({as_of}, -1), 'MM'),
                              INTERVAL 1 MONTH)) AS mes
    ),
    eventos AS (
      SELECT h3, setor, greatest(trunc(data_inicio_atividade, 'MM'), DATE'{history_start}') AS mes,
             1 AS abertura, 0 AS baixa
      FROM {estabelecimentos}
      UNION ALL
      SELECT h3, setor, greatest(trunc(data_situacao_cadastral, 'MM'), DATE'{history_start}'), 0, 1
      FROM {estabelecimentos} WHERE encerrada
    ),
    mensal AS (
      SELECT h3, setor, mes, sum(abertura) AS aberturas, sum(baixa) AS baixas
      FROM eventos GROUP BY h3, setor, mes
    ),
    grade AS (   -- todo hexágono com contexto × todo setor × todo mês: zeros explícitos
      SELECT c.h3, s.setor, m.mes
      FROM base c
      CROSS JOIN (SELECT DISTINCT setor FROM {estabelecimentos}) s
      CROSS JOIN meses m
    ),
    painel AS (
      SELECT g.h3, g.setor, g.mes,
             coalesce(e.aberturas, 0) AS aberturas, coalesce(e.baixas, 0) AS baixas,
             sum(coalesce(e.aberturas, 0) - coalesce(e.baixas, 0))
               OVER (PARTITION BY g.h3, g.setor ORDER BY g.mes) AS ativos,
             sum(coalesce(e.aberturas, 0)) OVER janela_24m AS aberturas_24m,
             sum(coalesce(e.baixas, 0)) OVER janela_24m AS baixas_24m
      FROM grade g LEFT JOIN mensal e ON e.h3 = g.h3 AND e.setor = g.setor AND e.mes = g.mes
      WINDOW janela_24m AS (PARTITION BY g.h3, g.setor ORDER BY g.mes ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
    ),
    vizinhos AS (   -- anéis 0, 1 e 2 de cada hexágono
      SELECT h3, v.cellid AS vizinho, v.distance AS anel
      FROM base LATERAL VIEW explode(h3_kringdistances(h3, 2)) t AS v
    )
    SELECT p.h3, p.setor, p.mes,
           max(CASE WHEN z.anel = 0 THEN n.aberturas END)      AS aberturas,
           max(CASE WHEN z.anel = 0 THEN n.baixas END)         AS baixas,
           max(CASE WHEN z.anel = 0 THEN n.ativos END)         AS conc_r0,
           sum(CASE WHEN z.anel <= 1 THEN n.ativos END)        AS conc_r1,
           sum(n.ativos)                                       AS conc_r2,
           sum(CASE WHEN z.anel <= 1 THEN n.aberturas_24m END) AS aberturas_24m_r1,
           sum(n.aberturas_24m)                                AS aberturas_24m_r2,
           sum(n.baixas_24m)                                   AS baixas_24m_r2
    FROM painel p
    JOIN vizinhos z ON z.h3 = p.h3
    JOIN painel n ON n.h3 = z.vizinho AND n.setor = p.setor AND n.mes = p.mes
    GROUP BY p.h3, p.setor, p.mes
    """


def hex_segmento_mes_sql(comercio: str, history_start: str, as_of: str = "current_date()") -> str:
    """Eventos mensais do comércio geral por hexágono e segmento, em formato ESPARSO.

    Só existem linhas para os meses em que algo aconteceu; quem consome acumula no tempo e soma
    nos anéis (geoscore.entorno). Além de aberturas e encerramentos, cada linha leva o que é
    preciso para duas medidas point-in-time:

    - idade média dos negócios ativos: `nascimento_*` é a soma do mês de nascimento (em meses
      desde o início do histórico, negativo para quem abriu antes) dos que abriram e dos que
      encerraram no mês. Acumulando a diferença tem-se a soma dos nascimentos de quem está ativo;
    - histórico de mortalidade: `aberturas_falharam_24m` conta, no mês da ABERTURA, quem encerrou
      antes de 24 meses. Só pode ser lido 25 meses depois, quando o desfecho já é conhecido.

    Como no painel dos setores, eventos anteriores ao início do histórico caem no primeiro mês.
    """
    return f"""
    WITH base AS (
      SELECT h3, segmento, data_inicio_atividade AS inicio, encerrada,
             greatest(coalesce(data_situacao_cadastral, data_inicio_atividade), data_inicio_atividade) AS fim,
             CAST(months_between(trunc(data_inicio_atividade, 'MM'), DATE'{history_start}') AS INT) AS nascimento
      FROM {comercio}
      WHERE h3 IS NOT NULL
    ),
    eventos AS (
      SELECT h3, segmento, greatest(trunc(inicio, 'MM'), DATE'{history_start}') AS mes,
             1 AS abertura, 0 AS baixa, nascimento,
             CAST(encerrada AND datediff(fim, inicio) < 730 AS INT) AS falhou_24m
      FROM base
      UNION ALL
      SELECT h3, segmento, greatest(trunc(fim, 'MM'), DATE'{history_start}'), 0, 1, nascimento, 0
      FROM base WHERE encerrada
    )
    SELECT h3, segmento, mes,
           sum(abertura) AS aberturas, sum(baixa) AS baixas,
           sum(abertura * nascimento) AS nascimento_aberturas, sum(baixa * nascimento) AS nascimento_baixas,
           sum(falhou_24m) AS aberturas_falharam_24m
    FROM eventos
    WHERE mes < trunc({as_of}, 'MM')          -- só meses fechados
    GROUP BY h3, segmento, mes
    """


def treino_sql(estabelecimentos: str, contexto: str, painel: str, train_start: str,
               as_of: str = "current_date()") -> str:
    """Uma linha por estabelecimento com 24 meses observados; features do mês ANTERIOR à abertura."""
    return f"""
    SELECT e.cnpj, e.h3, e.setor, c.bloco,
           f.mes AS mes_estado,
           c.cod_municipio, c.populacao, c.domicilios, c.enderecos_nao_residenciais, c.renda_pc, c.empregos,
           c.dist_estacao_km, c.publico_alvo_pct, c.pib_pc, c.salario_medio,
           f.conc_r0, f.conc_r1, f.conc_r2, f.aberturas_24m_r1, f.aberturas_24m_r2, f.baixas_24m_r2,
           CAST(NOT (e.encerrada AND datediff(e.data_situacao_cadastral, e.data_inicio_atividade) < 730) AS INT)
             AS sobreviveu_24m
    FROM {estabelecimentos} e
    JOIN {contexto} c ON c.h3 = e.h3
    JOIN {painel} f
      ON f.h3 = e.h3 AND f.setor = e.setor
     AND f.mes = add_months(trunc(e.data_inicio_atividade, 'MM'), -1)   -- point-in-time
    WHERE e.data_inicio_atividade >= DATE'{train_start}'
      AND date_add(e.data_inicio_atividade, 730) <= {as_of}
    """


def escoragem_sql(contexto: str, painel: str) -> str:
    """Todo par (hexágono, setor) no último mês fechado: o cenário de um novo entrante hoje."""
    return f"""
    SELECT f.*, c.bloco, c.cod_municipio, c.populacao, c.domicilios, c.enderecos_nao_residenciais,
           c.renda_pc, c.empregos, c.dist_estacao_km, c.publico_alvo_pct, c.pib_pc, c.salario_medio
    FROM {painel} f JOIN {contexto} c ON c.h3 = f.h3
    WHERE f.mes = (SELECT max(mes) FROM {painel})
    """
