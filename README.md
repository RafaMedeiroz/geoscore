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
![Folha de metodologia: os modelos e as leituras da validação](docs/geoscore-metodologia.jpg)

> **Os dados do app são reais.** Estabelecimentos da base aberta de CNPJ da Receita Federal
> (referência 2026-12); endereços e população do IBGE (CNEFE e Censo 2022). O repositório também
> traz uma cidade sintética, que passa pelo mesmo pipeline sem baixar nada (`make demo`).

> **O que a validação mostrou.** Em blocos espaciais o modelo chega a 0,615 de AUC, mas a maior
> parte disso é época, não lugar: só o mês de abertura dá 0,596, e mês mais setor, 0,619, acima
> do modelo. Entre negócios do mesmo setor abertos no mesmo ano o AUC é 0,535, contra 0,525 de
> quem só conhece o calendário; prevendo para a frente no tempo, 0,540 contra 0,529 da taxa do
> setor. O endereço explica pouco da sobrevivência em 24 meses. O que este repositório entrega de sólido é a engenharia de dados e
> uma validação que não deixa o número parecer melhor do que é. Detalhes em
> [Resultados](#resultados-com-dado-real) e em [docs/validacao.md](docs/validacao.md).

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

**Como ler o índice, dado o que a validação mostrou:** a saturação é uma contagem e pode ser
lida ao pé da letra. A sobrevivência prevista separa pouco um endereço do outro; serve para
descartar extremos, não para escolher entre duas áreas parecidas.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/), Python 3.12 e Java 8, 11 ou 17 (para o Spark).

```bash
make setup   # ambiente virtual com as versões exatas do uv.lock
make app     # http://localhost:8000, com os artefatos reais já versionados em app/data
make check   # o que a CI roda: ruff, mypy e os 67 testes
```

Para refazer tudo a partir das fontes:

```bash
make ingest     # baixa cerca de 6,6 GB da Receita e do IBGE e grava ~540 MB (uns 25 min)
make real       # lakehouse, modelos e artefatos do app
make validacao  # estudo de validação completo; reescreve docs/validacao.md e as tabelas deste README
```

O estudo grava cada etapa concluída. Se for interrompido, `python -m geoscore.estudo --source real
--retomar` continua de onde parou; em máquina ocupada, `--threads 2` evita que as threads do
treino fiquem esperando umas pelas outras.

Sem baixar nada, o mesmo fluxo roda sobre uma cidade sintética:

```bash
make demo      # gera a cidade, roda lakehouse e modelos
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
| Silver | `lakehouse/scd2.py`, `transforms.py` | Histórico SCD2, geocodificação por CEP e número, população e perfil do Censo por hexágono, comércio de todas as atividades por segmento |
| Gold | `lakehouse/transforms.py` | Painel mensal de ativos, aberturas e encerramentos, com anéis de vizinhança; eventos mensais do comércio geral |
| Modelos | `features.py`, `entorno.py`, `models/` | Features lidas da gold; gradient boosting e rede de grafos; campeão e desafiante |
| Validação | `models/evaluate.py`, `estudo.py`, `relatorio.py` | Validação espacial, temporal e combinada; referências simples; bootstrap; sensibilidade do rótulo; features candidatas |
| App | `app/` | API e interface, lendo só os arquivos de `app/data/` |

Números da execução com dado real:

| | |
|---|---|
| Linhas lidas da Receita (estabelecimentos do país) | 74,8 milhões, nenhuma malformada |
| Registros da capital, de qualquer atividade | 6,7 milhões |
| Estabelecimentos dos seis setores | 385.117 |
| Endereços do CNEFE na capital | 5,7 milhões |
| Setores censitários | 27.301 |
| Tabelas Delta | 17 |
| Painel gold (hexágono × setor × mês, de 2000 a 2026) | 3,7 milhões de linhas |
| Eventos do comércio geral (hexágono × segmento × mês com movimento) | 2,5 milhões de linhas |
| Aberturas com 24 meses de observação (treino) | 165.905 |

Nesta máquina, com outras cargas rodando ao mesmo tempo, o lakehouse levou 3,5 minutos e o
estudo de validação, cerca de meia hora com duas threads, a maior parte na rede de grafos.

## Resultados com dado real

As tabelas desta seção são geradas por `make validacao` a partir de
[docs/resultados/validacao_real.json](docs/resultados/validacao_real.json); o relatório completo,
com calibração por decil e todas as variáveis, está em [docs/validacao.md](docs/validacao.md).
As métricas de antes deste estudo ficaram guardadas em
[docs/resultados/antes-2026-12-24/](docs/resultados/antes-2026-12-24/).

### Validação espacial e referências simples

Cinco folds de blocos H3 (cerca de 36 km² cada): o lugar avaliado nunca está na região usada
para treinar. AUC e precisão média são médias dos folds; 0,5 de AUC é acaso. A precisão média
é a do encerramento, que é a classe rara (21,5% das aberturas) e a que interessa detectar.

<!-- validacao:espacial -->
| Modelo | AUC | ± dp | Faixa dos folds | AUC dentro de setor e ano | Precisão média (encerramento) | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Taxa do setor (ignora o local) | 0,550 | 0,015 | 0,529 a 0,568 | 0,500 | 0,233 | 0,167 | 0,010 |
| Só o mês de abertura | 0,596 | 0,005 | — | 0,526 | 0,269 | 0,165 | — |
| Setor + mês de abertura | 0,619 | 0,005 | — | 0,525 | 0,286 | 0,164 | — |
| Melhor variável do modelo sozinha (`rotatividade_24m_r2`) | 0,579 | 0,008 | — | 0,502 | 0,247 | 0,166 | — |
| Gradient boosting | 0,615 | 0,009 | 0,602 a 0,627 | 0,535 | 0,290 | 0,164 | 0,005 |
| Rede de grafos (GraphSAGE) | 0,617 | 0,013 | 0,601 a 0,634 | 0,539 | 0,291 | 0,164 | 0,004 |
<!-- /validacao:espacial -->

- **O mês de abertura, sozinho, quase empata com o modelo.** A taxa de sobrevivência muda de
  ano para ano (crises, pandemia, mutirões de inaptidão da Receita), e o modelo, sem ver a data,
  aprende a época por tabela: contagens de concorrentes crescem com o tempo. Setor mais mês de
  abertura, que não sabe nada do endereço, fica acima do gradient boosting.
- **A coluna mais próxima do sinal do local é "dentro de setor e ano".** Ela só compara
  negócios do mesmo setor abertos no mesmo ano, no mesmo fold. Ali o modelo faz 0,535 e a
  referência de calendário, 0,525, porque o mês dentro do ano ainda conta. O que sobra para o
  endereço é a diferença: cerca de 0,01.
- **As variáveis que parecem fortes sozinhas são relógios.** A rotatividade local, a melhor do
  modelo isolada, faz 0,579 no geral e 0,502 dentro de setor e ano.
- **A rede de grafos empata com o gradient boosting no espaço e perde no tempo.** Em blocos
  espaciais venceu em 2 dos 5 folds, por 0,0022 de AUC em média; na validação temporal ficou
  abaixo nos 8 anos. A regra fixada antes do teste pede mais de 0,005 para trocar um modelo mais
  barato e explicável, então o gradient boosting segue em uso e a rede fica como desafiante.
- **As probabilidades são bem calibradas dentro da amostra** (erro médio de 0,5 ponto
  percentual), mas isso também depende da época: ver a validação temporal.

### O mesmo modelo em três desenhos de validação

<!-- validacao:desenhos -->
| Desenho da validação | Taxa do setor | Gradient boosting | Rede de grafos |
|---|---|---|---|
| Folds sorteados linha a linha (ingênua) | — | 0,629 | — |
| Blocos espaciais (5 folds) | 0,550 ± 0,015 | 0,615 ± 0,009 | 0,617 ± 0,013 |
| Temporal (2017 a 2024, ano a ano) | 0,529 ± 0,018 | 0,540 ± 0,025 | 0,525 ± 0,028 |
| Lugar novo e ano futuro ao mesmo tempo | 0,538 ± 0,028 | 0,543 ± 0,030 | — |
<!-- /validacao:desenhos -->

Na validação temporal cada ano é previsto por um modelo treinado só com aberturas cujo desfecho
de 24 meses já era conhecido em 1º de janeiro daquele ano. Como treino e teste nunca são da
mesma época, o atalho do calendário some e sobra o que o produto de fato entrega:

<!-- validacao:anos -->
| Ano das aberturas | Linhas de treino | Linhas de teste | Sobrevivem 24 meses | Taxa do setor | Gradient boosting | Rede de grafos |
|---|---|---|---|---|---|---|
| 2017 | 25.166 | 10.798 | 79,7% | 0,541 | 0,522 | 0,518 |
| 2018 | 34.805 | 12.086 | 81,4% | 0,527 | 0,522 | 0,521 |
| 2019 | 45.222 | 14.876 | 77,5% | 0,496 | 0,527 | 0,482 |
| 2020 | 56.020 | 18.521 | 75,0% | 0,517 | 0,504 | 0,497 |
| 2021 | 68.106 | 19.030 | 75,7% | 0,519 | 0,542 | 0,521 |
| 2022 | 82.982 | 15.489 | 70,0% | 0,539 | 0,575 | 0,544 |
| 2023 | 101.503 | 14.931 | 75,4% | 0,538 | 0,554 | 0,549 |
| 2024 | 120.533 | 14.952 | 73,5% | 0,552 | 0,570 | 0,568 |
<!-- /validacao:anos -->

- **Para a frente no tempo o ganho sobre a taxa do setor é de 0,011 de AUC.** É diferente de
  zero (intervalo abaixo), e é pouco. Em 2017, 2018 e 2020 o modelo ficou abaixo da taxa do setor.
- **A rede de grafos generaliza pior no tempo:** 0,525, abaixo até da taxa do setor.
- **A calibração piora fora da época do treino:** o erro médio sobe de 0,5 para 5,1 pontos
  percentuais, porque o nível de sobrevivência muda de um ano para o outro e o modelo carrega o
  nível do passado.
- **Validação ingênua engana duas vezes.** Sortear folds linha a linha infla o AUC para 0,629;
  e mesmo a validação por blocos, sozinha, deixava passar o efeito da época.

### Incerteza das diferenças

Bootstrap com 200 reamostragens de blocos espaciais inteiros dentro de cada fold (na temporal,
de meses de abertura dentro de cada ano). Reamostrar linhas trataria negócios vizinhos como
independentes. Não há linha para rede de grafos contra gradient boosting no espacial: a
validação espacial da rede foi reaproveitada do `metricas.json` do pipeline, que não guarda as
previsões; a comparação fold a fold está no item acima.

<!-- validacao:bootstrap -->
| Diferença de AUC | Estimativa | Intervalo de 95% |
|---|---|---|
| Gradient boosting − taxa do setor (espacial) | +0,0639 | +0,0577 a +0,0689 |
| Gradient boosting − taxa do setor (temporal) | +0,0112 | +0,0073 a +0,0149 |
| Rede de grafos − gradient boosting (temporal) | -0,0149 | -0,0200 a -0,0094 |
<!-- /validacao:bootstrap -->

### Sensibilidade do rótulo: como tratar INAPTA

O rótulo conta INAPTA (omissa de declarações, sem baixa formal) como encerramento, na data da
inaptidão. O estudo refaz painel e rótulo em dois cenários alternativos, pela implementação de
referência em NumPy, a mesma que o teste de paridade compara com a gold em SQL.

<!-- validacao:sensibilidade -->
| Tratamento de INAPTA | Linhas | Sobrevivem 24 meses | AUC da taxa do setor | AUC do gradient boosting | AUC dentro de setor e ano | Precisão média (encerramento) |
|---|---|---|---|---|---|---|
| INAPTA encerra (regra em uso) | 165.905 | 78,5% | 0,550 | 0,616 ± 0,010 | 0,536 | 0,289 |
| INAPTA segue ativa | 165.905 | 79,2% | 0,550 | 0,609 ± 0,010 | 0,531 | 0,274 |
| Sem os INAPTOS | 133.507 | 74,2% | 0,563 | 0,614 ± 0,012 | 0,544 | 0,341 |
<!-- /validacao:sensibilidade -->

A conclusão não depende dessa escolha. Embora 17% dos estabelecimentos estejam INAPTOS hoje,
a inaptidão quase sempre chega depois dos 24 meses: dos encerramentos precoces, 48.621 são
baixas e só 1.149 são inaptidões. A primeira linha também dá a medida do ruído: são as mesmas
165.905 linhas e as mesmas features do modelo em uso (a paridade com a gold é exata), em outra
ordem, e o AUC sai 0,616 em vez de 0,615. Diferenças de 0,001 não significam nada.

### O que foi tentado para melhorar o sinal

Três grupos de features candidatas, todas point-in-time e calculadas com dado que já estava na
máquina, comparados com a base nos mesmos folds:

- **Comércio do entorno** (19 features): todos os 6,7 milhões de estabelecimentos da capital,
  de qualquer atividade, em 13 segmentos. Composição, densidade, diversidade, idade média e
  rotatividade no anel 1.
- **Histórico local de encerramentos** (2 features): parcela das aberturas vizinhas que
  encerraram antes de 24 meses, contando só as que já tinham desfecho conhecido.
- **Controle de época** (1 feature): o mês de abertura, para o modelo atribuir ao calendário o
  que é do calendário. Na escoragem é constante.

<!-- validacao:candidatas -->
| Acrescentado à base | Features | AUC espacial (ganho) | IC 95% do ganho | Ganho dentro de setor e ano | Ganho temporal | Recomendado |
|---|---|---|---|---|---|---|
| Comércio do entorno | 19 | 0,6167 (+0,0017) | -0,0009 a +0,0042 | +0,0021 | -0,0009 | não |
| Histórico local de encerramentos | 2 | 0,6184 (+0,0034) | +0,0010 a +0,0054 | +0,0048 | -0,0017 | não |
| Controle de época | 1 | 0,6238 (+0,0087) | +0,0059 a +0,0122 | +0,0106 | -0,0009 | não |
<!-- /validacao:candidatas -->

**Nenhum grupo foi adotado.** Entorno e histórico ficam abaixo da margem de 0,005 no AUC
espacial e não melhoram a previsão para a frente no tempo. O controle de época passa da margem
no espacial e melhora a leitura dentro de setor e ano, mas na validação temporal não ajuda:
a época futura é justamente o que ele não conhece. O critério das duas últimas colunas foi
acrescentado depois de ver o efeito da época, e está marcado assim no código
(`estudo.py`): vale menos do que uma regra fixada antes.

É um resultado negativo, e é o principal achado: com cadastro, endereços e Censo, o endereço
explica pouco de quem fecha em 24 meses. O que falta provavelmente não é mais agregação do
mesmo dado, e sim outro tipo de dado: porte e regime do negócio, aluguel, fluxo de rua.

### Por setor

AUC do gradient boosting na validação espacial, dentro de cada setor. Como na tabela geral,
esse número ainda inclui o efeito da época.

<!-- validacao:setores -->
| Setor | Aberturas | Sobrevivem 24 meses | AUC |
|---|---|---|---|
| Restaurante | 60.108 | 75,5% | 0,614 |
| Café e lanchonete | 55.271 | 77,7% | 0,586 |
| Minimercado | 28.647 | 84,3% | 0,583 |
| Academia | 7.571 | 84,5% | 0,580 |
| Pet shop | 10.777 | 76,9% | 0,571 |
| Farmácia | 3.531 | 89,3% | 0,521 |
<!-- /validacao:setores -->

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
No simulador o local pesa mais do que pesou no dado real: é uma premissa otimista do gerador.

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
5. **A garantia.** `make check`. O teste de paridade compara o painel em SQL com uma
   implementação de referência em NumPy; o de execução incremental roda o lakehouse três vezes;
   os de pipeline fabricam os extratos e conferem o contrato de arquivos do app sem subir o Spark.
6. **A validação.** [docs/validacao.md](docs/validacao.md): o mesmo modelo lido de três jeitos, e
   por que o número mais bonito não é o que vale.
7. **A produção.** [databricks/README.md](databricks/README.md): cada peça local e seu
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
  abertura. O teste cobre um concorrente que abre no mesmo mês, depois do avaliado. O que
  depende do desfecho de outros negócios espera 25 meses, até o desfecho ser conhecido, e a
  suavização usa a taxa da cidade no mesmo mês, nunca a do histórico inteiro.
- **Features sensíveis às fontes.** Uma feature cuja fonte não existe no landing sai do modelo,
  da explicação e da interface sem mudança de código. Foi assim que renda e transporte saíram
  no dado real e o perfil do Censo entrou.
- **Candidata não é adotada.** `features.py` separa as features do modelo em uso das que estão
  em avaliação. Um grupo só muda de lista se passar pelo estudo; nenhum passou.
- **Três desenhos de validação**, com a época de parada da rede escolhida sempre fora do teste:
  em um fold de treino, na espacial; na coorte mais recente do treino, na temporal.
- **Regra de troca de modelo fixada antes do teste.** O desafiante só assume com margem maior
  que 0,005 de AUC. Critério criado depois de ver resultado é marcado como tal.
- **Tabelas do README geradas.** `relatorio.py` escreve as tabelas de resultado a partir do JSON
  do estudo; o que está entre marcadores não é digitado.
- **Dados pessoais fora.** Telefones e e-mails da Receita são gravados em branco já na ingestão;
  o nome fantasia não chega à bronze. Nenhuma variável de cor ou raça do Censo é usada.
- **App desacoplado.** O app só conhece o contrato de arquivos em `app/data/`.
- **Ambiente e qualidade travados.** `uv.lock` fixa as versões; ruff e mypy rodam limpos; a CI
  (`.github/workflows/ci.yml`) roda lint, tipos e todos os testes, que não dependem do landing real.

## Limitações conhecidas

- **O sinal do local é fraco.** Ver [Resultados](#resultados-com-dado-real). O índice de
  oportunidade herda essa fraqueza na parte de sobrevivência, que pesa 60% da nota.
- **Sobrevivência não é faturamento.** O alvo é o negócio seguir ativo no cadastro.
- **O endereço é o de hoje.** A Receita publica o cadastro atual: quem mudou de endereço aparece
  no lugar novo em todo o histórico. Só com vários retratos mensais o SCD2 corrige isso.
- **Um retrato só.** O dado real tem um único mês da Receita; o SCD2 só mostra mudanças na
  cidade sintética.
- **Sem renda por bairro.** O Censo 2022 não publica rendimento por setor censitário. Idade e
  tipo de domicílio entram como aproximação do perfil do público.
- **Sem empregos nem transporte.** Essas fontes existem na cidade sintética e ainda não têm
  equivalente no landing real.
- **Nada sobre o negócio em si.** Porte, regime (MEI ou não), matriz ou filial e capital social
  não entram. É provável que expliquem mais do que o endereço.
- **Bordas da cidade.** Com o corte de 5 mil moradores, áreas pouco povoadas e quase sem
  concorrentes sobem no ranking de alguns setores. Há poucas aberturas no histórico ali, então
  a previsão é menos confiável do que nas áreas densas.
- **O dado não vê aluguel, ponto disponível, shopping nem fluxo de rua.**
- **"Inapto" conta como encerrado.** A análise de sensibilidade mostra que a conclusão não muda
  com a escolha; a regra segue a mesma.
- **Comércio do entorno localizado pelo CEP**, sem tentar o número: 94,7% dos 6,7 milhões de
  estabelecimentos são localizados assim, e o restante fica fora dessas contagens.
- **Uma suavização do modelo em uso olha o histórico inteiro.** A rotatividade local é puxada
  para a taxa média de todos os meses, um único número; as features candidatas já usam a taxa
  do próprio mês. O efeito é mínimo, mas não é estritamente point-in-time.
- **Nome das áreas é aproximado:** vem do distrito de referência mais próximo, não da malha
  oficial de distritos.
- **O desenho do Databricks não foi executado** e ainda não inclui as duas tabelas do comércio
  geral (`silver.comercio_geral`, `gold.hex_segmento_mes`).
- O baseline usa o HistGradientBoosting do scikit-learn no lugar do LightGBM, que no macOS
  exige instalar `libomp` à parte. A rede de grafos é PyTorch puro.
- A explicação do score é por contraste (troca o grupo pela mediana e mede a diferença), não
  um valor de Shapley, e é sempre calculada no gradient boosting.
- As funções H3 rodam como UDFs em Python. Na escala de uma cidade isso leva segundos; para o
  país, as nativas do Databricks fazem diferença.
- A biblioteca do mapa e os tiles vêm de CDNs (unpkg e OpenFreeMap).

## Próximos passos

Cada um depende de dado que não está na máquina. Nada disto foi baixado.

| Passo | O que baixar | Para quê |
|---|---|---|
| Mais meses da Receita | `Estabelecimentos0.zip` a `Estabelecimentos9.zip` de cada mês em `arquivos.receitafederal.gov.br` (pasta `AAAA-MM`): 5,5 GB por mês, que viram cerca de 330 MB depois do filtro da capital | Histórico SCD2 com mudanças reais e endereço correto em cada época |
| Dados do negócio | `Empresas0.zip` a `Empresas9.zip` e `Simples.zip` do mesmo mês (tamanho não conferido) | Porte, natureza jurídica, capital social e MEI como controles: separar o efeito do negócio do efeito do endereço |
| Âncoras de fluxo | Shoppings, estações e terminais do OpenStreetMap, por consulta à Overpass API no retângulo da capital (estimativa: poucos MB) ou pelo extrato `sudeste-latest.osm.pbf` da Geofabrik (tamanho não conferido, ordem de 1 GB) | Distância a polos de fluxo, que o cadastro não descreve |
| Empregos | Microdados da RAIS no PDET (tamanho não conferido). A base pública vai até o município; o endereço do vínculo exige a base identificada, de acesso restrito | Demanda de quem trabalha na região, não só de quem mora |

Sem baixar nada: recalibrar as probabilidades na época mais recente antes de escorar, revisar o
peso da sobrevivência no índice à luz do sinal fraco, e levar o fluxo para o Databricks seguindo
[databricks/README.md](databricks/README.md).

## Estrutura

```
src/geoscore/
  ingest.py, synth.py      ingestão das fontes reais e cidade sintética
  lakehouse/               sessão Spark + Delta, transformações, SCD2, executor
  features.py, entorno.py  painel -> features adotadas e candidatas
  models/                  gradient boosting, rede de grafos e validação (evaluate.py)
  scoring.py, pipeline.py  índice de oportunidade, explicação e orquestração
  estudo.py, relatorio.py  estudo de validação e relatório em Markdown
app/                       FastAPI (app.py), interface (static/), artefatos reais (data/)
databricks/                desenho de produção: não executado
docs/                      capturas de tela, validacao.md e resultados em JSON
tests/                     features, entorno, modelos, validação, pipeline, API, ingestão, lakehouse
data/                      landing, lakehouse e extratos (gerados; fora do versionamento)
.github/workflows/ci.yml   lint, tipos e testes
```
