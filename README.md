# GeoScore

Mapa de potencial comercial por microrregião, feito com dado público real. Para cada hexágono
H3 da cidade de São Paulo (cerca de 0,74 km²) e cada setor de atividade, o GeoScore estima a
chance de um novo negócio seguir ativo após 24 meses, mede a saturação do entorno e combina os
dois em um índice de oportunidade.

O projeto roda inteiro na máquina local: ingestão da Receita Federal e do IBGE, lakehouse em
Spark e Delta Lake, modelos em scikit-learn e PyTorch, API e interface. O Databricks é o
destino de produção e está descrito em [databricks/README.md](databricks/README.md).

![Detalhe de uma área: índice, fatores e entorno](docs/geoscore-detalhe.jpg)
![Relevo 3D do índice de oportunidade](docs/geoscore-3d.jpg)

> **Os dados do app são reais.** Estabelecimentos da base aberta de CNPJ da Receita Federal
> (referência 2026-12); endereços e população do IBGE (CNEFE e Censo 2022). O repositório também
> traz uma cidade sintética, que passa pelo mesmo pipeline sem baixar nada (`make demo`).

## A dor

Redes de varejo, franquias, adquirentes e bancos PJ decidem onde abrir loja e onde prospectar
com base em intuição e planilha. Um ponto errado custa a obra, o estoque e meses de prejuízo.
Quem resolve isso hoje são consultorias de geomarketing, com ticket alto e modelo fechado.

## O que o produto entrega

| No mapa | Como é calculado |
|---|---|
| **Sobrevivência** | Probabilidade prevista de um novo negócio do setor não encerrar em 24 meses |
| **Saturação** | Concorrentes ativos no entorno (o hexágono e os 6 vizinhos, cerca de 5 km²) por 10 mil moradores |
| **Oportunidade** | Posição de 0 a 100, dentro do setor, de uma nota com 60% de sobrevivência e 40% de baixa saturação |
| **Por que este score** | Efeito de cada grupo de fatores, comparado a um entorno típico da cidade |

Setores: farmácia, restaurante, café e lanchonete, academia, pet shop e minimercado. Uma área só
recebe índice se o entorno tiver pelo menos 5 mil moradores: 1.426 das 2.047 áreas da cidade.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/), Python 3.12 e Java 8, 11 ou 17 (para o Spark).

```bash
make setup   # ambiente virtual e dependências
make app     # http://localhost:8000, com os artefatos reais já versionados em app/data
make test    # 32 testes
```

Para refazer tudo a partir das fontes:

```bash
make ingest  # baixa cerca de 6,6 GB da Receita e do IBGE e grava ~540 MB (uns 25 min)
make real    # lakehouse, modelos e artefatos do app (uns 11 min)
```

Sem baixar nada, o mesmo fluxo roda sobre uma cidade sintética:

```bash
make demo      # gera a cidade, roda lakehouse e modelos (cerca de 8 min)
make demo-app  # http://localhost:8002
```

Na primeira execução o Spark baixa os jars do Delta Lake; depois disso só o mapa-base do app
usa a rede.

## Arquitetura

```
 LANDING ───────────▶ BRONZE ────────▶ SILVER ──────────────▶ GOLD ───────────▶ MODELOS ─────▶ APP
 arquivos da          Delta, carga     SCD2 por MERGE         painel mensal     gradient       FastAPI +
 Receita e do IBGE    incremental      geocodificação         hex × setor       boosting e     MapLibre
 (ou sintéticos, no   por mês de       população e perfil     point-in-time     rede de
 mesmo layout)        referência       por hexágono (H3)                        grafos
```

| Etapa | Onde está | O que faz |
|---|---|---|
| Landing | `src/geoscore/ingest.py` ou `synth.py` | Download filtrado das fontes reais, ou cidade sintética no mesmo layout |
| Bronze | `lakehouse/run.py` | Lê só os meses de referência ainda não carregados |
| Silver | `lakehouse/scd2.py`, `transforms.py` | Histórico SCD2, geocodificação por CEP e número, população e perfil do Censo por hexágono |
| Gold | `lakehouse/transforms.py` | Painel mensal de ativos, aberturas e encerramentos, com anéis de vizinhança |
| Modelos | `features.py`, `models/` | Features lidas da gold; validação cruzada espacial; campeão e desafiante |
| App | `app/` | API e interface, lendo só os arquivos de `app/data/` |

Números da execução com dado real:

| | |
|---|---|
| Linhas lidas da Receita (estabelecimentos do país) | 74,8 milhões, nenhuma malformada |
| Registros da capital, de qualquer atividade | 6,7 milhões |
| Estabelecimentos dos seis setores | 385.117 |
| Endereços do CNEFE na capital | 5,7 milhões |
| Setores censitários | 27.301 |
| Tabelas Delta | 15 |
| Painel gold (hexágono × setor × mês, de 2000 a 2026) | 3,7 milhões de linhas |
| Aberturas com 24 meses de observação (treino) | 165.905 |

O lakehouse leva cerca de 2,5 minutos; a validação dos modelos, uns 6.

## Resultados com dado real

Validação cruzada espacial em 5 folds de blocos H3 (cerca de 36 km² cada): o lugar avaliado
nunca está na região usada para treinar. AUC e PR-AUC são médias dos folds; 0,5 de AUC é acaso.

| Modelo | AUC | PR-AUC | Brier |
|---|---|---|---|
| Taxa do setor (ignora o local) | 0,550 | 0,811 | 0,167 |
| Gradient boosting com features de anel | 0,615 | 0,850 | 0,164 |
| Rede de grafos GraphSAGE (PyTorch) | 0,617 | 0,851 | 0,164 |

- **O local explica parte da sobrevivência, não a maior parte.** O ganho sobre a taxa do setor é
  de 0,065 de AUC. É um sinal real e modesto: o índice serve para ordenar áreas e descartar as
  piores, não para prometer que um negócio vai dar certo.
- **A rede de grafos empata com o baseline.** Venceu em 2 dos 5 folds, por 0,0022 de AUC em
  média. A regra fixada antes do teste pede mais de 0,005 para trocar um modelo mais barato e
  explicável, então o gradient boosting segue em uso e a rede fica como desafiante.
- **Validação ingênua engana.** Com folds sorteados linha a linha, o AUC do gradient boosting
  sobe para 0,629: é o otimismo de avaliar em lugares que o modelo praticamente já viu.

O sinal muda bastante de um setor para outro:

| Setor | Aberturas | Sobrevivem 24 meses | AUC |
|---|---|---|---|
| Restaurante | 60.108 | 75,5% | 0,614 |
| Café e lanchonete | 55.271 | 77,7% | 0,586 |
| Minimercado | 28.647 | 84,3% | 0,583 |
| Academia | 7.571 | 84,5% | 0,580 |
| Pet shop | 10.777 | 76,9% | 0,571 |
| Farmácia | 3.531 | 89,3% | 0,521 |

Em farmácia o modelo quase não separa bons e maus pontos: nove em cada dez sobrevivem, e o que
sobra depende mais do negócio do que do endereço. Ali o índice é, na prática, um mapa de
saturação.

**O que mais pesa na previsão** (parcela do efeito médio de cada grupo de fatores):

| Fator | Peso |
|---|---|
| Comércio vizinho (negócios dos outros setores no entorno) | 28% |
| Concorrência direta | 27% |
| Perfil dos moradores (idade, apartamentos, tamanho dos domicílios) | 16% |
| Endereços de comércio e serviços no entorno | 13% |
| População do entorno | 12% |
| Rotatividade local | 5% |

## A cidade sintética

`make demo` gera uma São Paulo simulada, com defeitos de propósito (baixa registrada com atraso,
número inexistente, CEP desconhecido), e grava os arquivos no layout das fontes reais. Ela existe
por três motivos: rodar o projeto inteiro sem baixar 6,6 GB; exercitar três retratos mensais e
o histórico SCD2; e ter um gabarito, porque só em dado simulado se conhece a probabilidade real
de cada local.

| Modelo | AUC |
|---|---|
| Taxa do setor | 0,528 |
| Gradient boosting | 0,638 |
| Rede de grafos | 0,642 |
| Teto teórico (conhece a probabilidade real do local) | 0,656 |

Esses números refletem as premissas do gerador e não valem como evidência do método. A
evidência é a tabela com dado real, acima. O que a simulação mostra é que os modelos recuperam
quase todo o sinal que existe, e que o teto fica longe de 1 mesmo quando a regra é conhecida.

## Roteiro de apresentação

1. **O produto.** `make app`: trocar de setor, clicar em uma área, ligar o 3D, abrir "Modelo e
   metodologia".
2. **O lakehouse.** `make lake`. A saída mostra as três camadas. Como o mês já foi carregado, a
   bronze responde "nenhuma referência nova": a carga é incremental.
3. **A qualidade.** `data/lake_real/_relatorio.json` lista cada regra e quantas linhas violaram:
   3,3% dos estabelecimentos não geocodificam e são descartados, 33% caem no centro do CEP,
   1.097 têm situação cadastral desconhecida.
4. **O SCD2.** `make demo` carrega três retratos mensais: 1.165 estabelecimentos ganham uma
   segunda versão, e o histórico Delta da tabela mostra um WRITE e dois MERGE.
5. **A garantia.** `make test`. O teste de paridade compara o painel em SQL com uma
   implementação de referência em NumPy; o de execução incremental roda o lakehouse três vezes.
6. **A produção.** [databricks/README.md](databricks/README.md): cada peça local e seu
   equivalente no Databricks.

## Decisões de engenharia

- **Um caminho só para dado real e sintético.** O gerador não entrega tabelas prontas: grava
  arquivos no layout das fontes, e os defeitos são descobertos pelo pipeline, não rotulados.
- **Lógica separada da plataforma.** `transforms.py` é PySpark puro. O executor local e os
  arquivos do Databricks são cascas em volta dele.
- **SCD2 com um único MERGE**, portanto atômico, e com as mesmas colunas de vigência que o
  Databricks gera.
- **População por domicílios, não por área.** A população de cada setor censitário é repartida
  pelos hexágonos na proporção dos domicílios do CNEFE, sem precisar da malha de polígonos. O
  mesmo peso leva idade e tipo de domicílio aos hexágonos.
- **Features point-in-time.** Toda feature de concorrência vem do painel no mês anterior à
  abertura. O teste cobre um concorrente que abre no mesmo mês, depois do avaliado.
- **Features sensíveis às fontes.** Uma feature cuja fonte não existe no landing sai do modelo,
  da explicação e da interface sem mudança de código. Foi assim que renda e transporte saíram
  no dado real e o perfil do Censo entrou.
- **Validação por blocos espaciais**, com a época de parada da rede escolhida em um fold de
  treino, nunca no de teste.
- **Regra de troca de modelo fixada antes do teste.** O desafiante só assume com margem maior
  que 0,005 de AUC.
- **Dados pessoais fora.** Telefones e e-mails da Receita são gravados em branco já na ingestão;
  o nome fantasia não chega à bronze. Nenhuma variável de cor ou raça do Censo é usada.
- **App desacoplado.** O app só conhece o contrato de arquivos em `app/data/`.

## Limitações conhecidas

- **Sobrevivência não é faturamento.** O alvo é o negócio seguir ativo no cadastro.
- **Sem renda por bairro.** O Censo 2022 não publica rendimento por setor censitário. Idade e
  tipo de domicílio entram como aproximação do perfil do público.
- **Sem empregos nem transporte.** Essas fontes existem na cidade sintética e ainda não têm
  equivalente no landing real.
- **Bordas da cidade.** Com o corte de 5 mil moradores, áreas pouco povoadas e quase sem
  concorrentes sobem no ranking de alguns setores. Há poucas aberturas no histórico ali, então
  a previsão é menos confiável do que nas áreas densas.
- **O dado não vê aluguel, ponto disponível, shopping nem fluxo de rua.**
- **"Inapto" conta como encerrado.** É uma decisão a testar com análise de sensibilidade.
- **Um retrato só.** O dado real tem um único mês da Receita; o SCD2 só mostra mudanças na
  cidade sintética.
- **Nome das áreas é aproximado:** vem do distrito de referência mais próximo, não da malha
  oficial de distritos.
- O baseline usa o HistGradientBoosting do scikit-learn no lugar do LightGBM, que no macOS
  exige instalar `libomp` à parte. A rede de grafos é PyTorch puro.
- A explicação do score é por contraste (troca o grupo pela mediana e mede a diferença), não
  um valor de Shapley, e é sempre calculada no gradient boosting.
- As funções H3 rodam como UDFs em Python. Na escala de uma cidade isso leva segundos; para o
  país, as nativas do Databricks fazem diferença.
- A biblioteca do mapa e os tiles vêm de CDNs (unpkg e OpenFreeMap).

## Próximos passos

1. Âncoras de fluxo: todo o comércio do CNPJ por segmento e shoppings do OpenStreetMap.
2. Empregos (RAIS) e transporte (GTFS) no landing real.
3. Mais meses da Receita, para o histórico SCD2 mostrar mudanças reais.
4. Validação no tempo: treinar até um ano e conferir as aberturas dos anos seguintes.
5. Levar para o Databricks seguindo [databricks/README.md](databricks/README.md).

## Estrutura

```
src/geoscore/
  ingest.py, synth.py      ingestão das fontes reais e cidade sintética
  lakehouse/               sessão Spark + Delta, transformações, SCD2, executor
  features.py, models/     painel -> features; gradient boosting e rede de grafos
  scoring.py, pipeline.py  índice de oportunidade, explicação e orquestração
app/                       FastAPI (app.py), interface (static/), artefatos reais (data/)
databricks/                desenho de produção: não executado
tests/                     features, modelos, API, ingestão, lakehouse, fontes ausentes
data/                      landing, lakehouse e extratos (gerados; fora do versionamento)
```

## Licença

Código sob a [licença MIT](LICENSE). Os dados vêm da base aberta de CNPJ da Receita Federal e
do IBGE (CNEFE e Censo 2022) e seguem os termos de cada fonte.
