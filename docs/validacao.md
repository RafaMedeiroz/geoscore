# Validação do modelo de sobrevivência

Gerado por `python -m geoscore.estudo` em 2026-12-24, sobre 165.905 aberturas com 24 meses de observação (data de corte 2026-12-01; 78,5% sobrevivem). O modelo em uso tem 22 features. A margem para adotar um desafiante é 0,005 de AUC.

## 1. Validação espacial e referências simples

Cinco folds de blocos H3 inteiros. AUC e precisão média são a média dos folds; `± dp` é o desvio-padrão entre eles. O AUC dentro de setor e ano só compara negócios do mesmo setor abertos no mesmo ano, no mesmo fold: tira da conta o efeito do ano, mas não o do mês dentro do ano, e por isso a referência de setor + mês de abertura, que não sabe nada do endereço, fica acima de 0,5 nessa coluna. O sinal do local é o que o modelo faz além dela.

| Modelo | AUC | ± dp | Faixa dos folds | AUC dentro de setor e ano | Precisão média (encerramento) | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Taxa do setor (ignora o local) | 0,550 | 0,015 | 0,529 a 0,568 | 0,500 | 0,233 | 0,167 | 0,010 |
| Só o mês de abertura | 0,596 | 0,005 | — | 0,526 | 0,269 | 0,165 | — |
| Setor + mês de abertura | 0,619 | 0,005 | — | 0,525 | 0,286 | 0,164 | — |
| Melhor variável do modelo sozinha (`rotatividade_24m_r2`) | 0,579 | 0,008 | — | 0,502 | 0,247 | 0,166 | — |
| Gradient boosting | 0,615 | 0,009 | 0,602 a 0,627 | 0,535 | 0,290 | 0,164 | 0,005 |
| Rede de grafos (GraphSAGE) | 0,617 | 0,013 | 0,601 a 0,634 | 0,539 | 0,291 | 0,164 | 0,004 |

## 2. O mesmo modelo em três desenhos de validação

AUC médio ± desvio-padrão entre folds (ou entre anos).

| Desenho da validação | Taxa do setor | Gradient boosting | Rede de grafos |
|---|---|---|---|
| Folds sorteados linha a linha (ingênua) | — | 0,629 | — |
| Blocos espaciais (5 folds) | 0,550 ± 0,015 | 0,615 ± 0,009 | 0,617 ± 0,013 |
| Temporal (2017 a 2024, ano a ano) | 0,529 ± 0,018 | 0,540 ± 0,025 | 0,525 ± 0,028 |
| Lugar novo e ano futuro ao mesmo tempo | 0,538 ± 0,028 | 0,543 ± 0,030 | — |

### Validação temporal, ano a ano

Cada ano é previsto por um modelo treinado só com aberturas cujo desfecho já era conhecido em 1º de janeiro daquele ano.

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

## 3. Incerteza das diferenças

Bootstrap com 200 reamostragens de blocos espaciais inteiros dentro de cada fold (na temporal, de meses de abertura dentro de cada ano).

| Diferença de AUC | Estimativa | Intervalo de 95% |
|---|---|---|
| Gradient boosting − taxa do setor (espacial) | +0,0639 | +0,0577 a +0,0689 |
| Gradient boosting − taxa do setor (temporal) | +0,0112 | +0,0073 a +0,0149 |
| Rede de grafos − gradient boosting (temporal) | -0,0149 | -0,0200 a -0,0094 |

A validação espacial da rede de grafos foi reaproveitada do `metricas.json` gravado pelo pipeline (mesma amostra, mesmos folds, gradient boosting idêntico fold a fold). Sem as previsões dela, não há intervalo para a diferença entre a rede e o gradient boosting na validação espacial.

## 4. O que cada variável explica sozinha

| Variável sozinha | AUC | AUC dentro de setor e ano | Precisão média (encerramento) |
|---|---|---|---|
| `mes_estado` | 0,596 | 0,526 | 0,269 |
| `rotatividade_24m_r2` | 0,579 | 0,502 | 0,247 |
| `aberturas_24m_r1` | 0,558 | 0,514 | 0,245 |
| `ativos_r1_restaurante` | 0,550 | 0,520 | 0,239 |
| `saturacao_r1` | 0,546 | 0,525 | 0,239 |
| `conc_r2` | 0,539 | 0,522 | 0,235 |
| `ativos_r1_pet_shop` | 0,538 | 0,502 | 0,232 |
| `conc_r1` | 0,536 | 0,516 | 0,233 |
| `ativos_r1_farmacia` | 0,535 | 0,506 | 0,228 |
| `ativos_r1_cafe_lanchonete` | 0,528 | 0,520 | 0,226 |

## 5. Sensibilidade do rótulo: como tratar INAPTA

Dos 372.231 estabelecimentos, 64.238 estão INAPTOS. Entre os encerramentos em menos de 24 meses, 48.621 são baixas e 1.149 são inaptidões. Painel e rótulo são refeitos em cada cenário.

| Tratamento de INAPTA | Linhas | Sobrevivem 24 meses | AUC da taxa do setor | AUC do gradient boosting | AUC dentro de setor e ano | Precisão média (encerramento) |
|---|---|---|---|---|---|---|
| INAPTA encerra (regra em uso) | 165.905 | 78,5% | 0,550 | 0,616 ± 0,010 | 0,536 | 0,289 |
| INAPTA segue ativa | 165.905 | 79,2% | 0,550 | 0,609 ± 0,010 | 0,531 | 0,274 |
| Sem os INAPTOS | 133.507 | 74,2% | 0,563 | 0,614 ± 0,012 | 0,544 | 0,341 |

## 6. Features candidatas

Cada grupo é somado à base e avaliado nos mesmos folds. Recomendado: ganho de AUC espacial acima da margem E ganho acima da margem nas duas leituras sem a época (dentro de setor e ano; temporal).

| Acrescentado à base | Features | AUC espacial (ganho) | IC 95% do ganho | Ganho dentro de setor e ano | Ganho temporal | Recomendado |
|---|---|---|---|---|---|---|
| Comércio do entorno | 19 | 0,6167 (+0,0017) | -0,0009 a +0,0042 | +0,0021 | -0,0009 | não |
| Histórico local de encerramentos | 2 | 0,6184 (+0,0034) | +0,0010 a +0,0054 | +0,0048 | -0,0017 | não |
| Controle de época | 1 | 0,6238 (+0,0087) | +0,0059 a +0,0122 | +0,0106 | -0,0009 | não |

## 7. Calibração do gradient boosting (validação espacial)

| Decil da previsão | Linhas | Sobrevivência prevista | Observada | Diferença (p.p.) |
|---|---|---|---|---|
| 1 | 16.591 | 65,8% | 66,7% | +0,9 |
| 2 | 16.591 | 71,2% | 70,7% | -0,5 |
| 3 | 16.591 | 73,9% | 73,8% | -0,1 |
| 4 | 16.591 | 76,4% | 76,0% | -0,4 |
| 5 | 16.591 | 78,3% | 78,6% | +0,3 |
| 6 | 16.590 | 79,9% | 79,7% | -0,2 |
| 7 | 16.590 | 81,5% | 80,3% | -1,2 |
| 8 | 16.590 | 83,8% | 82,9% | -0,9 |
| 9 | 16.590 | 86,8% | 86,8% | +0,1 |
| 10 | 16.590 | 90,4% | 90,1% | -0,3 |

## 8. Por setor

| Setor | Aberturas | Sobrevivem 24 meses | AUC |
|---|---|---|---|
| Restaurante | 60.108 | 75,5% | 0,614 |
| Café e lanchonete | 55.271 | 77,7% | 0,586 |
| Minimercado | 28.647 | 84,3% | 0,583 |
| Academia | 7.571 | 84,5% | 0,580 |
| Pet shop | 10.777 | 76,9% | 0,571 |
| Farmácia | 3.531 | 89,3% | 0,521 |
