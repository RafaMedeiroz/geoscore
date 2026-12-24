# Do local para o Databricks

O GeoScore roda hoje inteiro na máquina local. Esta pasta descreve como o mesmo fluxo iria
para produção no Databricks. **Nada aqui foi executado**: os arquivos são o desenho da
solução, escritos para reutilizar as funções que já rodam localmente.

## Por que a migração é pequena

A lógica de dados mora em um único módulo, `src/geoscore/lakehouse/transforms.py`, feito de
funções PySpark puras e de SQL. O executor local e os arquivos desta pasta são duas cascas em
volta do mesmo módulo.

| Etapa | Hoje, local | Em produção, Databricks |
|---|---|---|
| Baixar as fontes | `python -m geoscore.ingest` grava em uma pasta | A mesma tarefa em um job, gravando em um Volume do Unity Catalog |
| Descobrir arquivos novos | O executor compara as pastas `ref=AAAA-MM` com o que a bronze já tem | Auto Loader (`cloudFiles`) |
| Formato das tabelas | Delta Lake em disco (`data/lake_*/`) | Delta Lake gerenciado pelo Unity Catalog |
| Histórico da situação cadastral | `scd2.apply_snapshot`, um MERGE do Delta | `create_auto_cdc_flow(stored_as_scd_type=2)` |
| Regras de qualidade | `Quality.expect` conta, descarta e grava no relatório | `@dp.expect` e `@dp.expect_or_drop` |
| Funções H3 no SQL | UDFs em Python com o mesmo nome e assinatura | Funções H3 nativas, com Photon |
| Orquestração | `python -m geoscore.pipeline` | Pipeline declarativo + job mensal (`databricks.yml`) |
| Treino e registro do modelo | Arquivos em `data/ml_*/` | MLflow e Unity Catalog, com alias `champion` |
| App | FastAPI lendo `app/data/` | Databricks Apps lendo de um Volume |

As colunas de vigência do SCD2 local já se chamam `__START_AT` e `__END_AT`, como as que o
Databricks gera, então quem consome a tabela não muda.

## O que cada arquivo mostra

- `pipelines/bronze.py`, `silver.py`, `gold.py`: as três camadas com os decoradores do
  Lakeflow. Cada função chama a mesma transformação que o executor local chama.
- `../databricks.yml`: o Asset Bundle com schema, volumes, pipeline, job mensal e app.

## O que precisaria ser validado no primeiro deploy

1. **Instalação do pacote no pipeline.** Os arquivos fazem `from geoscore.lakehouse import
   transforms`; o bundle instala o projeto no ambiente do pipeline. O pacote hoje puxa PyTorch,
   que o pipeline não usa: vale separar as dependências antes.
2. **Auto Loader lendo `.csv.gz`** com o schema explícito dos estabelecimentos.
3. **`create_auto_cdc_flow`** com o mês de referência como sequência. O resultado esperado é o
   mesmo do MERGE local, que tem teste.
4. **Nomes das funções H3** (`h3_longlatash3string`, `h3_toparent`, `h3_kringdistances` com os
   campos `cellid` e `distance`). Localmente rodam as UDFs equivalentes.
5. **Saída para a internet** a partir do workspace, para a tarefa de ingestão.
6. **Especificação do ambiente serverless** do job.

## O que o dado real já mostrou

O fluxo local rodou de ponta a ponta com o dado real da cidade de São Paulo (referência 2026-12):

- A base de CNPJ está em um compartilhamento Nextcloud da Receita, listado via WebDAV, com
  pastas mensais desde 2023-05. Os dez arquivos de estabelecimentos somam 74,8 milhões de linhas
  no país; 6,7 milhões são da capital e nenhuma veio malformada no layout de 30 colunas.
- O Censo básico de São Paulo tem 27.301 setores e soma 11.451.999 pessoas, o total oficial.
  97,1% dessa população foi alocada aos hexágonos pelos domicílios do CNEFE.
- Os agregados por setor do Censo 2022 não trazem renda. Renda, empregos e transporte ficam
  fora do modelo, e o fluxo trata isso sozinho; o perfil dos moradores (idade e tipo de
  domicílio) entra no lugar.
- 63,6% dos estabelecimentos do estudo foram localizados pelo endereço exato, 33,0% pelo centro
  do CEP e 3,3% ficaram sem localização.
- A regra atual (`SITUACOES_ENCERRADAS`) conta "inapto" como encerrado; é uma decisão a testar.
