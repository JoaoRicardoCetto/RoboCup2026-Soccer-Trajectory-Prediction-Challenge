# Delineamento de Experimentos para Calibração de um MLP Residual na Predição de Trajetórias no Soccer Simulation 2D

## Resumo

Este trabalho aplicou um Delineamento de Experimentos (Design of Experiments, DoE) fatorial completo de dois níveis para avaliar a influência de dez hiperparâmetros no treinamento de um MLP residual destinado à predição de trajetórias. Foram avaliadas todas as combinações dos níveis definidos para os fatores, totalizando `2^10 = 1.024` configurações. Cada configuração foi repetida com três sementes aleatórias, resultando em 3.072 treinamentos executados em CUDA. A variável resposta foi o erro médio global de validação, para o qual valores menores são preferíveis. A melhor configuração observada obteve erro médio de validação de `2,372409` com desvio padrão de `0,004621`. As evidências descritivas, a regressão, a importância por permutação e a ANOVA exploratória apontaram `num_layers`, `dropout`, `hidden_size`, `learning_rate` e `residual_scale` como os fatores prioritários para refinamento. O experimento identifica uma região promissora do espaço de hiperparâmetros, mas requer confirmação com sementes adicionais e avaliação final em dados independentes.

**Palavras-chave:** predição de trajetórias; Soccer Simulation 2D; MLP residual; otimização de hiperparâmetros; delineamento de experimentos.

## 1. Introdução

Modelos neurais para predição de trajetórias dependem de escolhas de arquitetura, regularização e otimização que podem alterar tanto a precisão quanto a estabilidade do treinamento. A busca manual ou cartesiana parcial de hiperparâmetros dificulta distinguir fatores realmente relevantes de variações causadas pela aleatoriedade da inicialização e da otimização.

Neste estudo, foi utilizado um DoE fatorial completo de dois níveis para caracterizar, em um domínio previamente definido, os efeitos de dez hiperparâmetros de um MLP residual. O objetivo não foi apenas selecionar uma configuração de menor erro, mas produzir evidências para priorizar os fatores de uma rodada posterior de refinamento.

## 2. Materiais e Métodos

### 2.1 Dados e protocolo de treinamento

O experimento utilizou o split HELIOS-CYRUS, composto por 552 cenas de treinamento e 147 cenas de validação. Em todas as execuções, foram mantidos constantes:

- arquitetura de predição residual com o modo de atributos `ball_context`;
- mistura residual com `alpha = 0,75`;
- máximo de 200 épocas e parada antecipada com paciência de 40 épocas;
- ausência de pesos temporais;
- avaliação no mesmo conjunto de validação.

Os treinamentos foram executados com PyTorch em CUDA em uma GPU NVIDIA GeForce RTX 3050 Laptop com 6 GB de memória. Para reduzir a influência de fontes estocásticas, cada configuração foi treinada com as sementes `20260624`, `20260625` e `20260626`.

### 2.2 Delineamento experimental

Foi empregado um delineamento fatorial completo de dois níveis. Com dez fatores, o desenho contém `2^10 = 1.024` configurações determinísticas; a repetição em três sementes gerou 3.072 execuções. Como todas as combinações foram observadas, não há aliasamento entre os efeitos no desenho. As interações apresentadas adiante, entretanto, são análises exploratórias e não estimativas de um modelo fatorial completo de todas as ordens.

| Fator | Nível baixo | Nível alto |
| --- | ---: | ---: |
| `history_frames` | 4 | 8 |
| `hidden_size` | 128 | 256 |
| `num_layers` | 2 | 3 |
| `dropout` | 0,05 | 0,10 |
| `residual_scale` | 0,14 | 0,22 |
| `batch_size` | 32 | 64 |
| `learning_rate` | 0,0004 | 0,0010 |
| `weight_decay` | 0,00005 | 0,00050 |
| `endpoint_weight` | 0,08 | 0,10 |
| `mse_weight` | 0,01 | 0,02 |

A resposta de cada configuração foi a média aritmética do `validation_error` das três sementes, denominada `mean_validation_error`. O desvio padrão entre as sementes foi registrado como medida de estabilidade. A execução foi concluída sem falhas: 3.072 de 3.072 treinamentos possuem status `completed`.

### 2.3 Análise estatística

O arquivo de configurações agregadas foi analisado por `DoE/hyperparameter_analysis.py`, usando `mean_validation_error` como resposta e direção `minimize`. `learning_rate` e `weight_decay` foram transformados por `log10` nos modelos de regressão, preservando os valores originais nas tabelas descritivas.

Foram aplicadas quatro perspectivas complementares:

1. estatísticas descritivas por nível;
2. regressões de efeitos principais (OLS, LassoCV e RidgeCV);
3. Random Forest com 500 árvores e importância por permutação;
4. ANOVA unifatorial exploratória para cada fator.

Também foram calculadas correlações entre o produto de cada par de fatores e a resposta. Esse indicador é usado somente para priorizar possíveis interações em experimentos futuros; ele não representa, por si só, um efeito causal de interação.

## 3. Resultados

### 3.1 Configuração de menor erro observada

A configuração `doe-0384` obteve o menor erro médio de validação observado: `2,372409 +/- 0,004621` em três sementes. Os valores de erro por semente variaram de `2,368869` a `2,377636`.

| Hiperparâmetro | Valor em `doe-0384` |
| --- | ---: |
| `history_frames` | 4 |
| `hidden_size` | 256 |
| `num_layers` | 2 |
| `dropout` | 0,10 |
| `residual_scale` | 0,22 |
| `batch_size` | 64 |
| `learning_rate` | 0,0010 |
| `weight_decay` | 0,00050 |
| `endpoint_weight` | 0,10 |
| `mse_weight` | 0,02 |

A segunda configuração, `doe-0380`, apresentou erro médio de `2,372411` e difere da melhor apenas em `weight_decay` (`0,00005`). A diferença de aproximadamente `0,000002` é muito menor que os desvios padrão observados. Portanto, o resultado não sustenta preferência prática entre esses dois níveis de `weight_decay`.

### 3.2 Efeitos por nível

A Tabela a seguir apresenta o erro médio considerando todas as 512 configurações em cada nível de um fator. A comparação marginal é útil para interpretar a tendência média, mas não substitui a análise das combinações entre fatores.

| Fator | Erro no nível baixo | Erro no nível alto | Nível de menor erro |
| --- | ---: | ---: | --- |
| `history_frames` | 2,419357 | 2,423138 | 4 |
| `hidden_size` | 2,428762 | 2,413733 | 256 |
| `num_layers` | 2,411157 | 2,431338 | 2 |
| `dropout` | 2,430917 | 2,411578 | 0,10 |
| `residual_scale` | 2,423923 | 2,418571 | 0,22 |
| `batch_size` | 2,420662 | 2,421833 | 32 |
| `learning_rate` | 2,425277 | 2,417218 | 0,0010 |
| `weight_decay` | 2,421249 | 2,421246 | 0,00050 |
| `endpoint_weight` | 2,421600 | 2,420895 | 0,10 |
| `mse_weight` | 2,421247 | 2,421248 | 0,01 |

Os efeitos marginais mais expressivos favoreceram duas camadas, `dropout = 0,10`, `hidden_size = 256` e `learning_rate = 0,001`. Em contraste, `weight_decay` e `mse_weight` apresentaram médias praticamente idênticas nos níveis avaliados.

### 3.3 Importância e significância exploratória

A regressão OLS de efeitos principais atingiu `R² = 0,7453` e RMSE de `0,009769` no conjunto de configurações. O resultado indica que os efeitos principais explicam parcela substantiva, mas não toda a variação do erro. O ranking consolidado combinou coeficientes de regressão, importância por permutação e p-valores da ANOVA.

| Fator | Importância por permutação | p-valor ANOVA | Escore consolidado |
| --- | ---: | ---: | ---: |
| `num_layers` | 0,789605 | 1,96e-72 | 1,0000 |
| `dropout` | 0,704799 | 9,68e-66 | 0,8889 |
| `hidden_size` | 0,519829 | 3,54e-38 | 0,7778 |
| `learning_rate` | 0,289287 | 1,73e-11 | 0,6667 |
| `residual_scale` | 0,151575 | 9,00e-06 | 0,5185 |
| `history_frames` | 0,193750 | 0,001755 | 0,4815 |
| `batch_size` | 0,150555 | 0,333468 | 0,3333 |
| `endpoint_weight` | 0,039781 | 0,560492 | 0,2222 |
| `weight_decay` | aproximadamente 0 | 0,997962 | 0,1111 |
| `mse_weight` | aproximadamente 0 | 0,999666 | 0,0000 |

Os p-valores são exploratórios e não foram corrigidos para múltiplas comparações. Ainda assim, a concordância entre os métodos posiciona `num_layers`, `dropout`, `hidden_size`, `learning_rate` e `residual_scale` como os cinco fatores mais apropriados para uma busca local subsequente. `history_frames` também apresentou associação estatisticamente detectável, porém com prioridade menor no ranking consolidado.

### 3.4 Interações candidatas

As maiores correlações absolutas entre produtos de pares de fatores e a resposta foram observadas para `hidden_size x dropout` (`0,6145`), `dropout x residual_scale` (`0,4970`), `dropout x endpoint_weight` (`0,4774`), `num_layers x endpoint_weight` (`0,4470`) e `dropout x learning_rate` (`0,4320`). Esses valores indicam que a interpretação isolada dos níveis pode ser insuficiente, particularmente para `dropout`, `hidden_size`, `residual_scale` e `learning_rate`.

Como o cálculo foi baseado em correlação do termo-produto com a resposta, esses pares devem orientar um novo experimento confirmatório, e não ser interpretados como efeitos de interação estimados de forma conclusiva.

## 4. Discussão

O DoE indicou que a redução do erro de validação no domínio avaliado está mais associada à profundidade da rede, à regularização por dropout, à largura da camada oculta e à taxa de aprendizado do que aos pesos `weight_decay` e `mse_weight` nos intervalos testados. A melhor configuração combina duas camadas, 256 unidades ocultas, `dropout = 0,10` e taxa de aprendizado de `0,001`, coerente com as tendências marginais dos quatro fatores de maior evidência.

Entretanto, a configuração de menor média não deve ser tomada como uma especificação definitiva. A diferença entre as duas melhores configurações é inferior à variabilidade entre sementes e ambas pertencem a uma região de desempenho praticamente equivalente. Além disso, a existência de interações candidatas limita conclusões baseadas somente em efeitos principais.

O próximo experimento deve concentrar a exploração em `num_layers`, `dropout`, `hidden_size`, `learning_rate` e `residual_scale`, mantendo os demais fatores fixados em níveis operacionalmente adequados. Recomenda-se avaliar uma vizinhança da configuração `doe-0384`, incluir explicitamente as interações mais promissoras e repetir as melhores candidatas com sementes adicionais. Após essa seleção, o modelo final deve ser avaliado uma única vez em um conjunto de teste independente, que não tenha participado da escolha de hiperparâmetros.

## 5. Limitações

Os resultados se restringem ao split HELIOS-CYRUS, à arquitetura residual e aos dois níveis testados para cada fator. Um nível fora do intervalo avaliado pode apresentar comportamento diferente. A variável resposta foi obtida no conjunto de validação usado para a seleção; portanto, não constitui uma estimativa imparcial de generalização final. A ANOVA e as correlações de interação foram empregadas de forma exploratória e não substituem um modelo confirmatório de interações com controle de múltiplos testes.

## 6. Reprodutibilidade

Os artefatos do experimento estão disponíveis no repositório:

- [desenho experimental](../.agent/doe/helios-cyrus-full-2p10x3/design.csv);
- [resultados por execução e semente](../.agent/doe/helios-cyrus-full-2p10x3/runs.csv);
- [resultados agregados por configuração](../.agent/doe/helios-cyrus-full-2p10x3/configuration_summary.csv);
- [saídas completas da análise estatística](../.agent/doe/helios-cyrus-full-2p10x3/analysis/);
- [checkpoint da melhor execução individual](../.agent/doe/helios-cyrus-full-2p10x3/best_model.pt).

O comando utilizado para a análise agregada foi:

```powershell
python DoE/hyperparameter_analysis.py `
  --input .agent/doe/helios-cyrus-full-2p10x3/configuration_summary.csv `
  --output-dir .agent/doe/helios-cyrus-full-2p10x3/analysis `
  --response mean_validation_error `
  --response-direction minimize `
  --factors history_frames hidden_size num_layers dropout residual_scale batch_size learning_rate weight_decay endpoint_weight mse_weight `
  --log-factors learning_rate weight_decay `
  --top-k-interactions 20 `
  --top-factors 5 `
  --n-estimators 500 `
  --seed 20260624
```
