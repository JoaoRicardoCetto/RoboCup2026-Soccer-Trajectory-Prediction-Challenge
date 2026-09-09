# Documentacao Cientifica dos Avancos Metodologicos

## Resumo

Este documento consolida os avancos metodologicos realizados para a predicao de trajetorias no RoboCup Soccer Simulation 2D. O trabalho evoluiu de uma solucao baseada em trajetorias de referencia e correcoes residuais para uma calibracao sistematica de um *Multilayer Perceptron* (MLP) residual em PyTorch. Foram desenvolvidos: organizacao e particionamento de cenas; uma rotina exploratoria de selecao de atributos; busca em grade; um Delineamento de Experimentos (Design of Experiments, DoE) fatorial completo de dois niveis; um refinamento local por desenho composto central; e um DoE completo de tres niveis para investigar curvaturas locais. A melhor configuracao confirmada no experimento mais recente foi obtida com dez sementes, apresentando erro medio de validacao de `2.364890` e desvio padrao de `0.012621` no split HELIOS-CYRUS. O resultado e adequado para congelamento da configuracao e avaliacao posterior em um conjunto de teste independente, mas nao deve ser interpretado como estimativa final e imparcial de generalizacao.

**Palavras-chave:** predicao de trajetorias; RoboCup Soccer Simulation 2D; aprendizagem profunda; MLP residual; busca em grade; delineamento de experimentos; superficie de resposta.

## 1. Objetivo e escopo

O objetivo do projeto e predizer os 30 quadros futuros das coordenadas avaliadas dos jogadores do time esquerdo e da bola a partir de observacoes de rastreamento do Soccer Simulation 2D. A metrica usada pelos experimentos e o erro medio global de validacao produzido pelo avaliador do projeto (`overall_average_error`); valores menores indicam melhor desempenho. Por se tratar de um problema de regressao de trajetorias, o termo *accuracy* nao e usado como medida de desempenho.

O escopo desta documentacao e a linha de pesquisa do MLP residual treinado sobre predicoes-base precomputadas. Outros componentes presentes no repositorio, como bibliotecas de templates, heuristicas, modelos temporais, ensembles e combinacoes por grupos de objetos, permanecem disponiveis como alternativas experimentais, mas nao foram os fatores manipulados nos DoEs descritos aqui.

## 2. Dados, organizacao e particionamento

O conjunto de dados foi organizado preservando tres tipos de arquivos associados a cada partida ou cena:

| Tipo de arquivo | Papel no processo |
| --- | --- |
| `.tracking.csv` | Serie temporal com posicoes e demais variaveis de rastreamento; e a fonte das entradas e dos alvos de trajetoria. |
| `.event.csv` | Eventos do jogo, utilizados por heuristicas e pela extracao de cenas de interesse. |
| `.player_types.csv` | Metadados dos tipos de jogadores, mantidos junto aos dados originais para consultas e extensoes posteriores. |

Foram adicionados utilitarios para catalogar arquivos de dados, extrair cenas, preservar a correspondencia entre entrada e *ground truth* e gerar particionamentos reproduziveis. O particionamento por partida pode ser ativado para impedir que cenas de um mesmo jogo sejam alocadas simultaneamente em treinamento e validacao, reduzindo o risco de vazamento de informacao.

Dois protocolos de validacao foram usados em momentos distintos do projeto e devem ser mantidos separados na interpretacao dos resultados:

| Protocolo | Origem e tamanho | Uso principal |
| --- | --- | --- |
| Busca em grade inicial | 215 cenas extraidas de `cyrus2024-helios2024`: 171 para treinamento e 44 para validacao. | Triagem inicial da arquitetura PyTorch residual. |
| DoEs posteriores | Split HELIOS-CYRUS externo: 552 cenas de treinamento e 147 de validacao. | Calibracao fatorial, refinamento local e investigacao de nao linearidades. |

Como os conjuntos, tamanhos e predicoes-base nao sao necessariamente identicos entre esses protocolos, valores absolutos de erro da busca em grade inicial nao devem ser comparados diretamente com os valores dos DoEs posteriores. Comparacoes de desempenho so sao validas dentro de um mesmo protocolo de dados e avaliacao.

## 3. Modelo residual e funcao objetivo

O modelo analisado recebe atributos construidos a partir do historico de rastreamento, de uma predicao-base baseada em templates e, no modo `ball_context`, de uma predicao heuristica complementar. A resposta supervisionada e o residuo entre a trajetoria-alvo e a predicao-base. Na inferencia, a correcao predita e combinada com a trajetoria-base; o parametro `alpha` controla a intensidade dessa mistura residual.

O modo de atributos `ball_context` inclui, alem do historico normalizado das coordenadas avaliadas, velocidade e aceleracao recentes, discordancia entre template e heuristica, resumos da trajetoria prevista da bola, movimento recente da bola, direcao em relacao ao gol e medidas de discordancia especificas da bola. O objetivo e fornecer ao MLP informacao contextual sobre a dinamica que uma trajetoria-base nao representa integralmente.

A arquitetura PyTorch e um MLP profundo composto por blocos `Linear -> LayerNorm -> GELU -> Dropout`, seguidos por uma camada de saida. A saida residual pode ser limitada por

`residual_scale * tanh(saida)`.

As entradas sao padronizadas com media e desvio padrao estimados somente no conjunto de treinamento. A otimizacao usa AdamW, agendamento cosseno da taxa de aprendizado, recorte de norma do gradiente em `1.0` e parada antecipada baseada na perda de validacao.

A funcao de perda e formada pela distancia euclidiana das coordenadas normalizadas no campo, acrescida de dois termos opcionais:

`L = media(d_t) + endpoint_weight * media(d_T) + mse_weight * MSE(predicao, alvo)`

em que `d_t` e a distancia no quadro futuro `t`, e `d_T` e a distancia no ultimo quadro previsto. Dessa forma, `endpoint_weight` enfatiza a qualidade no horizonte final e `mse_weight` adiciona uma penalizacao quadratica auxiliar.

## 4. Selecao exploratoria de atributos

Foi criado o utilitario [`solution/chi2_select_fdr_features.py`](../solution/chi2_select_fdr_features.py) para uma verificacao exploratoria de atributos numericos presentes nos arquivos de rastreamento. A rotina executa as seguintes etapas:

1. seleciona as colunas numericas, excluindo identificadores, ciclo, placar e colunas de parada;
2. usa a ultima observacao de cada entrada como vetor de atributos;
3. le um alvo escalar continuo, por padrao a coordenada final `b_x` da bola;
4. discretiza o alvo em quantis;
5. aplica normalizacao min-max para tornar os atributos nao negativos;
6. executa `SelectFdr(score_func=chi2, alpha=0.05)` e retorna o resultado de `fit_transform(X, y)` junto com escores, valores de `p` e indicador de selecao.

Essa abordagem e apropriada apenas como triagem univariada de um alvo discretizado. Ela nao modela conjuntamente as coordenadas bidimensionais `(b_x, b_y)`, nao considera a sequencia completa de 30 quadros e nao mede diretamente a utilidade de um atributo para o MLP residual. Por isso, nenhum resultado de Qui-Quadrado foi usado para remover atributos do pipeline treinado ou para fundamentar os resultados dos DoEs. A rotina permanece como instrumento diagnostico, nao como etapa de selecao de atributos da solucao atual.

## 5. Busca em grade inicial

A busca em grade foi implementada em [`solution/grid_search_torch_residual_mlp.py`](../solution/grid_search_torch_residual_mlp.py), com definicoes de configuracao em [`solution/stp_baseline/hyperparameter_grid.py`](../solution/stp_baseline/hyperparameter_grid.py). Ela expande o produto cartesiano dos hiperparametros, treina cada configuracao, seleciona o melhor valor de `alpha` dentre os valores testados e ordena os resultados por erro de validacao.

No protocolo inicial de 171/44 cenas, foi executada uma busca em duas etapas. A primeira avaliou 12 configuracoes, variando principalmente largura, profundidade e dropout. A segunda avaliou 27 configuracoes na regiao mais promissora, com variacoes de `residual_scale`, `learning_rate`, `weight_decay` e `alpha`. A configuracao de menor erro individual na segunda etapa foi:

| Hiperparametro | Valor |
| --- | ---: |
| `history_frames` | 6 |
| `hidden_size` | 128 |
| `num_layers` | 3 |
| `dropout` | 0.10 |
| `residual_scale` | 0.22 |
| `batch_size` | 64 |
| `learning_rate` | 0.001 |
| `weight_decay` | 0.0002 |
| `endpoint_weight` | 0.10 |
| `mse_weight` | 0.02 |
| `alpha` | 0.75 |

O erro da predicao-base nesse protocolo foi `3.3680`. A melhor execucao individual da busca atingiu `3.0663`, uma reducao absoluta de `0.3017` e relativa de aproximadamente `8.96%` em relacao a essa linha de base. A configuracao foi reexecutada com tres sementes (`20260624`, `20260625` e `20260626`) e apresentou erro medio de `3.082609` com desvio padrao de `0.014803`. Essa repeticao mostrou que o menor resultado individual era consistente com melhora sobre a base, mas tambem que a escolha por uma unica seed subestima a incerteza do treinamento estocastico.

## 6. DoE fatorial completo de dois niveis

### 6.1 Delineamento e execucao

Para substituir a busca local por uma analise sistematica, foi desenvolvido um DoE fatorial completo `2^10`, gerado por [`DoE/generate_residual_mlp_doe_design.py`](generate_residual_mlp_doe_design.py). Os dez fatores foram avaliados em dois niveis, produzindo 1.024 configuracoes sem aliasamento entre efeitos no desenho completo. Cada configuracao foi repetida com tres seeds, totalizando 3.072 treinamentos.

| Fator | Nivel baixo | Nivel alto |
| --- | ---: | ---: |
| `history_frames` | 4 | 8 |
| `hidden_size` | 128 | 256 |
| `num_layers` | 2 | 3 |
| `dropout` | 0.05 | 0.10 |
| `residual_scale` | 0.14 | 0.22 |
| `batch_size` | 32 | 64 |
| `learning_rate` | 0.0004 | 0.0010 |
| `weight_decay` | 0.00005 | 0.00050 |
| `endpoint_weight` | 0.08 | 0.10 |
| `mse_weight` | 0.01 | 0.02 |

Foram mantidos constantes `alpha = 0.75`, maximo de 200 epocas, paciencia de 40 epocas, modo `ball_context` e ausencia de pesos temporais. A execucao foi realizada em CUDA em uma GPU NVIDIA GeForce RTX 3050 Laptop com 6 GB de memoria. As seeds foram `20260624`, `20260625` e `20260626`.

O executor passou a aceitar `--design-csv`, de modo que a mesma infraestrutura pode executar tanto a grade cartesiana convencional quanto desenhos experimentais externos. Cada execucao recebe `run_id`, `configuration_id`, seed, valores de todos os fatores, metricas e estado. O modo `--resume` ignora somente execucoes ja concluidas, preserva falhas com mensagem de erro e permite continuar o experimento apos interrupcoes. Checkpoints individuais sao armazenados durante a execucao, evitando a perda do melhor modelo em retomadas.

### 6.2 Variavel resposta e analise

Para cada configuracao, a resposta foi a media do `validation_error` nas tres seeds, denominada `mean_validation_error`. O desvio padrao entre seeds foi preservado como indicador de estabilidade. As 3.072 execucoes foram concluidas sem falhas.

O analisador [`DoE/hyperparameter_analysis.py`](hyperparameter_analysis.py) foi adaptado para problemas de minimizacao e aplicou analise descritiva por nivel, regressao de efeitos principais (OLS, LassoCV e RidgeCV), Random Forest com importancia por permutacao, ANOVA unifatorial exploratoria e priorizacao de interacoes candidatas. `learning_rate` e `weight_decay` foram transformados por `log10` nas analises de regressao. Os valores de `configuration_id`, seeds, status, metricas auxiliares e caminhos de modelo foram excluidos da lista de fatores.

### 6.3 Resultados

A melhor configuracao observada no DoE completo foi `doe-0384`, com erro medio de `2.372409` e desvio padrao de `0.004621` em tres seeds:

| Hiperparametro | Valor |
| --- | ---: |
| `history_frames` | 4 |
| `hidden_size` | 256 |
| `num_layers` | 2 |
| `dropout` | 0.10 |
| `residual_scale` | 0.22 |
| `batch_size` | 64 |
| `learning_rate` | 0.0010 |
| `weight_decay` | 0.00050 |
| `endpoint_weight` | 0.10 |
| `mse_weight` | 0.02 |

A regressao OLS de efeitos principais explicou cerca de `74.53%` da variacao entre as medias de configuracao (`R2 = 0.7453`; RMSE = `0.009769`). A combinacao de regressao, importancia por permutacao e ANOVA priorizou os seguintes fatores para refinamento: `num_layers`, `dropout`, `hidden_size`, `learning_rate` e `residual_scale`.

Os efeitos marginais favoreceram, no intervalo avaliado, duas camadas, `dropout = 0.10`, `hidden_size = 256` e `learning_rate = 0.001`. `weight_decay` e `mse_weight` tiveram medias praticamente indistinguiveis entre os dois niveis. Essas conclusoes sao validas como efeitos medios dentro do dominio testado; nao provam causalidade isolada nem garantem comportamento fora dos niveis avaliados.

Cinco configuracoes do rastreamento inicial tambem receberam sete seeds adicionais. As medias dessas novas sete repeticoes ficaram proximas de `2.3906` para as melhores candidatas, acima das medias iniciais de tres seeds. Como essa primeira confirmacao armazenou identificadores independentes e nao produziu uma agregacao unica de 10 seeds, ela foi utilizada como evidencia de variabilidade entre sementes, e nao como criterio final de escolha de configuracao. Essa limitacao motivou a estrategia de agregacao explicita adotada no DoE de tres niveis.

## 7. Refinamento local por desenho composto central

Com base nos cinco fatores prioritarios, foi implementado um refinamento local por desenho composto central de quatro fatores continuos: `hidden_size`, `dropout`, `learning_rate` e `residual_scale`. O numero de camadas foi mantido em dois, pois apresentou efeito principal forte e o melhor ponto do DoE completo tinha esse valor. Tambem foram fixados `history_frames = 4`, `batch_size = 64`, `weight_decay = 0.0005`, `endpoint_weight = 0.10` e `mse_weight = 0.02`.

O desenho efetivamente executado conteve 25 configuracoes: 16 vertices fatoriais, 8 pontos axiais e 1 ponto central. Com tres seeds por configuracao, foram realizados 75 treinamentos sem falhas. O gerador e documentado em [`DoE/generate_residual_mlp_refinement_design.py`](generate_residual_mlp_refinement_design.py).

A melhor configuracao local, `refine-006`, obteve erro medio de `2.366408` com desvio padrao de `0.002082`:

| Hiperparametro | Valor |
| --- | ---: |
| `history_frames` | 4 |
| `hidden_size` | 224 |
| `num_layers` | 2 |
| `dropout` | 0.115 |
| `residual_scale` | 0.24 |
| `batch_size` | 64 |
| `learning_rate` | 0.000708 |
| `weight_decay` | 0.0005 |
| `endpoint_weight` | 0.10 |
| `mse_weight` | 0.02 |

O refinamento indicou uma melhora nominal em relacao ao melhor ponto do DoE de dois niveis, mas ainda possuia apenas tres repeticoes por configuracao e tratava a regiao local com um modelo limitado. Portanto, ele foi usado para definir a vizinhanca do experimento seguinte, nao como selecao definitiva do modelo.

## 8. DoE completo de tres niveis e confirmacao por sementes

### 8.1 Motivacao e desenho

O DoE de dois niveis estima tendencias entre extremos, mas nao permite identificar curvatura local. Por recomendacao metodologica, foi criado um desenho fatorial completo `3^5` para testar tres niveis dos cinco hiperparametros mais relevantes. O gerador deterministico esta em [`DoE/generate_residual_mlp_three_level_design.py`](generate_residual_mlp_three_level_design.py).

| Fator | Nivel 1 | Nivel 2 | Nivel 3 |
| --- | ---: | ---: | ---: |
| `num_layers` | 1 | 2 | 3 |
| `hidden_size` | 192 | 224 | 256 |
| `dropout` | 0.085 | 0.115 | 0.130 |
| `learning_rate` | 0.000500 | 0.000708 | 0.001000 |
| `residual_scale` | 0.20 | 0.24 | 0.26 |

Os demais fatores foram mantidos na melhor regiao observada: `history_frames = 4`, `batch_size = 64`, `weight_decay = 0.0005`, `endpoint_weight = 0.10`, `mse_weight = 0.02`, `alpha = 0.75`, no maximo 200 epocas, paciencia 40, modo `ball_context` e sem pesos temporais. A taxa de aprendizado foi modelada em escala `log10` nas analises estatisticas.

O desenho possui 243 configuracoes, com 81 ocorrencias de cada nivel de cada fator. A triagem inicial usou tres sementes por configuracao e produziu 729 treinamentos. As cinco menores medias foram selecionadas de modo deterministico para sete repeticoes adicionais, usando as seeds de `20260627` a `20260703`. Assim, a etapa de confirmacao adicionou 35 treinamentos e a rodada completa totalizou 764 treinamentos, todos concluido sem falhas.

### 8.2 Agregacao e criterio de selecao

Foi criado [`DoE/aggregate_residual_mlp_three_level_confirmation.py`](aggregate_residual_mlp_three_level_confirmation.py) para combinar as tres repeticoes de triagem e as sete repeticoes adicionais. Ao contrario da confirmacao anterior, o script preserva o mesmo `configuration_id` e exige exatamente dez seeds por configuracao antes de gerar o resumo final. O arquivo agregado guarda separadamente as estatisticas da selecao inicial, da confirmacao e do conjunto completo de dez seeds.

Na triagem, `three-level-152` apresentou a menor media em tres seeds (`2.361179`). Depois de incorporar as sete repeticoes adicionais, a ordem mudou. A melhor configuracao confirmada passou a ser `three-level-162`, fato que evidencia a importancia de nao selecionar uma configuracao final apenas pela menor media obtida com poucas seeds.

| Posicao final | Configuracao | Media em 3 seeds | Media em 7 seeds adicionais | Media em 10 seeds | Desvio padrao em 10 seeds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `three-level-162` | 2.364463 | 2.365073 | **2.364890** | 0.012621 |
| 2 | `three-level-152` | 2.361179 | 2.378310 | 2.373171 | 0.011114 |
| 3 | `three-level-150` | 2.364647 | 2.377988 | 2.373986 | 0.016195 |
| 4 | `three-level-135` | 2.364217 | 2.379947 | 2.375228 | 0.011762 |
| 5 | `three-level-151` | 2.362542 | 2.383058 | 2.376903 | 0.015958 |

A configuracao final selecionada e:

| Hiperparametro | Valor |
| --- | ---: |
| `history_frames` | 4 |
| `hidden_size` | 256 |
| `num_layers` | 2 |
| `dropout` | 0.130 |
| `residual_scale` | 0.26 |
| `batch_size` | 64 |
| `learning_rate` | 0.001000 |
| `weight_decay` | 0.0005 |
| `endpoint_weight` | 0.10 |
| `mse_weight` | 0.02 |
| `alpha` | 0.75 |

O menor erro de uma execucao individual do desenho de tres niveis foi `2.345251`, mas esse valor nao foi utilizado como criterio de escolha por representar somente uma seed. O checkpoint promovido corresponde a configuracao `three-level-162`, selecionada pela media agregada de dez seeds.

## 9. Analise estatistica do experimento de tres niveis

O analisador foi estendido para ajustar uma superficie de resposta de segunda ordem usando os 729 resultados individuais da triagem. `num_layers` foi tratado como fator categorico; `hidden_size`, `dropout`, `log10(learning_rate)` e `residual_scale` foram tratados como continuos. A seed entrou apenas como bloco categorico para absorver parte da variacao sistematica do treinamento, sem participar do ranking de hiperparametros.

Para evitar que repeticoes da mesma configuracao aparecessem simultaneamente em treino e validacao da analise estatistica, a avaliacao cruzada foi agrupada por `configuration_id` (`GroupKFold`). Foram comparados um modelo linear de efeitos principais e uma superficie quadratica com termos lineares, quadrados e interacoes de segunda ordem.

| Modelo | R2 de treino | RMSE de treino | R2 em validacao cruzada | RMSE em validacao cruzada |
| --- | ---: | ---: | ---: | ---: |
| Efeitos principais lineares | 0.464354 | 0.016163 | 0.457155 | 0.016271 |
| Superficie quadratica | 0.477065 | 0.015970 | 0.459866 | 0.016230 |

O modelo quadratico apresentou ganho pequeno, mas consistente, na validacao cruzada. Entre os termos nao lineares e interacoes avaliados, somente `hidden_size^2` foi sustentado pelo teste OLS (`p = 0.002374`). Nenhuma interacao de segunda ordem atingiu o criterio exploratorio de `p < 0.05`. O coeficiente quadratico negativo, obtido sobre o pre-processamento padronizado, indica curvatura local na resposta associada a `hidden_size`; ele nao deve ser interpretado diretamente como efeito em unidades originais.

Na analise das 243 medias por configuracao, os fatores mais relevantes foram `num_layers`, `dropout` e `hidden_size`. A ANOVA exploratoria identificou associacoes para `num_layers` (`p = 1.36e-41`), `dropout` (`p = 7.06e-08`) e `hidden_size` (`p = 0.0137`), enquanto `learning_rate` e `residual_scale` nao tiveram evidencia marginal suficiente nesse ajuste. Esses valores nao receberam correcao para multiplas comparacoes e devem ser interpretados como apoio a priorizacao experimental, nao como prova confirmatoria isolada.

## 10. Sintese da evolucao experimental

| Etapa | Protocolo | Escala experimental | Melhor resultado reportado | Papel metodologico |
| --- | --- | ---: | ---: | --- |
| Busca em grade | 171/44 cenas | 12 + 27 execucoes; confirmacao em 3 seeds | `3.082609 +/- 0.014803` na configuracao validada | Identificou uma regiao inicial e confirmou ganho de aproximadamente 8.96% sobre a predicao-base desse protocolo. |
| DoE `2^10` | HELIOS-CYRUS, 552/147 cenas | 1.024 configuracoes x 3 seeds = 3.072 treinos | `2.372409 +/- 0.004621` | Priorizou cinco fatores de maior relevancia. |
| Desenho composto central | HELIOS-CYRUS, 552/147 cenas | 25 configuracoes x 3 seeds = 75 treinos | `2.366408 +/- 0.002082` | Refinou a regiao do melhor ponto inicial. |
| DoE `3^5` | HELIOS-CYRUS, 552/147 cenas | 243 configuracoes x 3 seeds = 729 treinos | `2.361179 +/- 0.002227` na triagem | Investigou tres niveis e nao linearidades locais. |
| Confirmacao final | HELIOS-CYRUS, 552/147 cenas | 5 configuracoes x 7 seeds adicionais = 35 treinos | **`2.364890 +/- 0.012621` em 10 seeds** | Reordenou as candidatas e definiu a configuracao final atual. |

O erro confirmado de `2.364890` e numericamente menor que o melhor valor de tres seeds do refinamento local (`2.366408`). A diferenca e pequena e as quantidades de seeds diferem; por isso, a conclusao apropriada e que o DoE de tres niveis produziu uma configuracao competitiva e confirmada, nao uma demonstracao forte de ganho definitivo sobre todas as rodadas anteriores.

## 11. Reprodutibilidade, artefatos e verificacao

Os principais artefatos reproduziveis estao versionados ou armazenados no diretorio `.agent`:

| Artefato | Conteudo |
| --- | --- |
| [`design.csv`](../.agent/doe/helios-cyrus-full-2p10x3/design.csv) | Desenho completo de dois niveis. |
| [`runs.csv`](../.agent/doe/helios-cyrus-full-2p10x3/runs.csv) | Uma linha por configuracao e seed do DoE `2^10`. |
| [`configuration_summary.csv`](../.agent/doe/helios-cyrus-full-2p10x3/configuration_summary.csv) | Medias e desvios por configuracao do DoE `2^10`. |
| [`design.csv`](../.agent/doe/helios-cyrus-three-level-3p5x3/design.csv) | Desenho completo de tres niveis. |
| [`runs.csv`](../.agent/doe/helios-cyrus-three-level-3p5x3/runs.csv) | 729 execucoes da triagem `3^5`. |
| [`final_configuration_summary.csv`](../.agent/doe/helios-cyrus-three-level-3p5x3/confirmation/final_configuration_summary.csv) | Comparacao final das cinco candidatas em dez seeds. |
| [`analysis-response-surface`](../.agent/doe/helios-cyrus-three-level-3p5x3/analysis-response-surface) | Ajustes lineares, superficie quadratica, coeficientes, ANOVA e importancia. |
| [`best_model.pt`](../.agent/doe/helios-cyrus-three-level-3p5x3/best_model.pt) | Checkpoint associado a configuracao confirmada `three-level-162`. |

Foram implementados testes automatizados para validar a expansao de grades, a geracao do desenho `3^5`, o balanceamento de niveis, a criacao de 729 identificadores unicos de execucao, a retomada por `--resume`, a agregacao de tres e sete seeds em dez repeticoes e a selecao por minimizacao. Tambem ha teste sintetico para detectar curvatura quadratica no analisador. A suite combinada executada ao final das alteracoes passou com 13 testes.

## 12. Limitacoes e proximo passo experimental

As conclusoes sao condicionais ao split HELIOS-CYRUS, ao MLP residual, as predicoes-base utilizadas e aos intervalos de hiperparametros avaliados. A mesma validacao foi usada para selecionar configuracoes em varias rodadas; logo, mesmo a media final de dez seeds pode conter otimismo de selecao. A evidencia de curvatura para `hidden_size` e local ao intervalo de 192 a 256 unidades e nao implica que a resposta se comporte quadraticamente fora dessa faixa.

O proximo passo natural e congelar integralmente a configuracao `three-level-162`, sem nova calibracao pelo conjunto de validacao, e avalia-la uma unica vez em um conjunto de teste independente. Esse teste deve reportar a mesma metrica global, resultados por objeto e, preferencialmente, intervalos de variacao entre seeds. Caso a avaliacao independente confirme o resultado, novas rodadas de DoE devem investigar somente questoes ainda abertas, como robustez entre confrontos de equipes, predicoes-base alternativas e possiveis extensoes temporais, evitando reutilizar indiscriminadamente o mesmo conjunto de validacao.

## 13. Execucao da etapa de teste independente

Em 9 de setembro de 2026, a configuracao `three-level-162` foi congelada e aplicada aos quatro arquivos completos disponiveis em `test-data`. Nenhum hiperparametro, checkpoint, `alpha`, peso de template ou regra de selecao foi alterado durante essa etapa. As predicoes foram geradas em CUDA com o checkpoint confirmado e com a biblioteca de templates do conjunto de treinamento HELIOS-CYRUS, usando `template_feature_mode = ball_motion`, `template_count = 10`, `template_weight = 0.78`, `ball_template_weight = 0.75` e `player_template_weight = 0.78`.

O validador estrutural aprovou os quatro arquivos de submissao. Entretanto, `test-data` nao possui um diretorio de *ground truth* separado para a metrica local. Tambem foi tentada a extracao de cenas rotuladas pelo protocolo de gols do projeto, mas nao foram encontradas cenas elegiveis para `goal_l`; portanto, nao e possivel calcular um erro de teste local sem alterar o protocolo de avaliacao depois da selecao do modelo. Nenhuma metrica de desempenho de teste e reportada nesta documentacao.

Os artefatos desta etapa sao a [submissao congelada](../.agent/independent-test-three-level-162/submission) e o [relatorio de validacao estrutural](../.agent/independent-test-three-level-162/submission-validation.md). A avaliacao quantitativa final depende do *ground truth* oficial ou de um novo conjunto de partidas rotulado, previamente definido e mantido fora de qualquer nova decisao de ajuste.
