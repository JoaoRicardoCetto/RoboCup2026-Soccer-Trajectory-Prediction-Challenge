# Trajectory Lab

Painel local de resultados e treinamento do RoboCup Soccer Trajectory Prediction. Interface em português, React + TypeScript, Canvas 2D, Recharts e Papa Parse. A análise funciona como site estático; o treinamento usa um serviço Python local opcional.

## Instalar e iniciar

Requisitos: Node.js 22.12+ e npm; Python 3.10+ com PyTorch, NumPy e Pandas para treinamento. Execute os comandos abaixo a partir da raiz do repositório `RoboCup2026-Soccer-Trajectory-Prediction-Challenge`:

```bash
cd dashboard
npm ci
python -m pip install -r ../requirements.txt -r ../requirements-torch.txt
npm run dev
```

O comando prepara o catálogo e inicia Vite e o serviço de treinamento em portas locais disponíveis (a partir de 5173 e 8787). Abra o endereço `127.0.0.1` informado pelo Vite, normalmente [http://127.0.0.1:5173](http://127.0.0.1:5173). Use esse endereço, não `localhost`, pois o serviço verifica a origem das requisições. Mantenha o terminal aberto enquanto usa o painel.

CUDA requer uma instalação compatível do PyTorch; o painel exibe a disponibilidade real. GPU não é obrigatória: o treinamento também aceita CPU. Abrir o painel não inicia um treino automaticamente. `Ctrl+C` encerra os serviços e o treino em andamento; recarregar ou fechar apenas a página não encerra o serviço.

Nas próximas execuções, entre em `dashboard` e use `npm run dev`; não é preciso reinstalar as dependências se elas não mudaram. Todos os demais comandos deste guia são executados nessa pasta.

### Ambiente virtual no Windows / PowerShell

Para isolar as dependências Python, use esta alternativa na pasta `dashboard`. Não é necessário ativar o ambiente nem alterar a política de execução do PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ../requirements.txt -r ../requirements-torch.txt
$env:TRAJECTORY_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
npm ci
npm run dev
```

Em um novo terminal, configure novamente `TRAJECTORY_PYTHON` antes de executar `npm run dev`. Se já possui um Python com CUDA configurado, a variável também pode apontar para o caminho absoluto desse interpretador, sem criar outro ambiente.

No Linux/macOS, use `python3 -m venv .venv`, instale as mesmas dependências com `.venv/bin/python -m pip install` e inicie com `TRAJECTORY_PYTHON="$PWD/.venv/bin/python" npm run dev`.

### Somente visualização, sem Python

```bash
npm ci
npm run prepare:data
npm run dev:static
```

Trajetórias, evolução e importação de experimentos continuam disponíveis. Os comandos de treinamento ficam desabilitados quando o serviço não está disponível. Os dados importados pelo navegador permanecem somente na sessão.

### Problemas comuns

- **Node incompatível:** confira `node --version`; o projeto requer Node.js 22.12 ou superior.
- **Python não encontrado ou dependências incompletas:** confira `python --version`, instale ambos os arquivos de requisitos no mesmo interpretador usado pelo serviço e configure `TRAJECTORY_PYTHON` se necessário.
- **Serviço de treinamento indisponível:** use `npm run dev`, aguarde a mensagem `Training API` no terminal e verifique os erros desse terminal. `npm run preview` e uma hospedagem estática não iniciam a API.
- **Porta ocupada:** o iniciador completo procura outra porta livre automaticamente. Abra o endereço realmente exibido; para escolher a porta inicial da interface, use `npm run dev -- --port 5180`.
- **Origem não autorizada:** abra a interface usando `http://127.0.0.1:<porta>`, exatamente como informado pelo Vite. O serviço aceita apenas a origem configurada ao iniciar.
- **Erro `EPERM` no `npm ci` no Windows:** encerre os servidores deste painel antes de reinstalar, pois arquivos nativos de dependências podem estar em uso.
- **CUDA indisponível:** selecione CPU ou automático. Não é necessário instalar CUDA para visualizar dados.
- **Datasets não encontrados:** os caminhos de treinamento são resolvidos na máquina do serviço, relativamente à raiz do repositório, não à pasta `dashboard`. Consulte os requisitos de dados abaixo.

## Treinamento local

A aba Treinamento integra o treinador existente `solution/train_torch_residual_mlp_from_base.py`, sem alterar sua arquitetura, otimizador, loss ou seleção de alpha. Uma execução treina um MLP residual e uma semente; não dispara o DoE completo nem treina todos os ramos do ensemble.

1. Informe nome e protocolo do split. Selecione features, alvo (todos, bola, defesa ou apoio) e CPU/CUDA/automático.
2. Preencha diretórios de histórico, previsão-base e referência para treino e validação. Caminhos são locais à máquina do serviço, absolutos ou relativos à raiz do repositório. Modos diferentes de `standard` exigem também previsões heurísticas.
3. Configure janela histórica, camadas, neurônios, dropout, escala residual, épocas, lote, taxa de aprendizado, weight decay, pesos de loss, paciência, semente e alphas de avaliação. O alpha zero é obrigatório como baseline.
4. Valide a configuração e inicie. O painel acompanha losses por época, melhor época, dispositivo e logs. A loss de validação não é o erro final de trajetória: consulte o relatório para a avaliação por alpha.
5. Baixe o checkpoint, relatório, configuração, progresso JSONL e log. Cancelar encerra o processo, sem disponibilizar checkpoint incompleto. A parada antecipada pode terminar antes do limite de épocas.

Os CSVs devem manter os mesmos nomes entre histórico/base/referência de cada split. **Bases, heurísticas e referências devem conter exatamente os 30 índices `#` posteriores ao histórico**, em ordem; uma partida completa não serve como referência de treinamento sem recorte. Há validação de colunas, números finitos, continuidade e repetição de cenas entre splits (nome ou histórico idêntico). A separação por partida/adversário ainda é responsabilidade do protocolo. Dados são lidos novamente antes de treinar; não edite os datasets durante a execução.

O exemplo HELIOS × Mars não é automaticamente usado como treino e validação. Nesta cópia não há um split completo de treinamento configurado: forneça seus diretórios. Não há geração automática de bases nem de datasets pela interface.

Resultados persistem em `dashboard/training-runs/<id>/`, fora do Git e do build público. Cada execução tem uma pasta própria; apenas um treino roda por vez. Recarregar o navegador não interrompe o processo. O serviço reabre o histórico após reiniciar e identifica execuções interrompidas. Fechar o serviço encerra o worker por detecção da conexão do processo pai; cancelamento não permite retomar pesos intermediários, mas a configuração pode ser reutilizada.

O serviço escuta somente em `127.0.0.1`, verifica Host/Origin, não aceita comandos shell e permite download apenas dos artefatos conhecidos da execução. É uma ferramenta local de usuário único, sem autenticação multiusuário; não exponha suas portas na rede. O build estático continua sem treinamento remoto e não contém datasets privados ou modelos gerados.

## Build estático

```bash
npm run build
npm run preview
```

`dist/` pode ser servido por um host estático, inclusive em subdiretório. O build não publica nada. Somente os cinco exemplos explicitamente catalogados e dois documentos são copiados para os assets públicos. Importações feitas no navegador não entram no build e não são enviadas a servidor.

## Dados e importação

- A primeira cena é HELIOS2024 × Mars, com duas previsões salvas e referência real.
- As quatro cenas do desafio têm previsão salva, sem referência real disponível.
- Para importar uma cena, selecione seu histórico e uma ou mais previsões, cada uma com um nome próprio. Os CSVs da mesma cena devem ter o mesmo nome, conforme o contrato do desafio; podem vir de pastas diferentes.
- Também é possível adicionar previsões ou uma referência à cena atual. A associação opcional com uma etapa habilita sua visualização na aba Evolução.
- Campos obrigatórios: `#`, `b_x`, `b_y`, `l1_x`, `l1_y`, …, `l11_x`, `l11_y`. `cycle` e coordenadas do time direito são opcionais. Valores presentes devem ser finitos.
- Cada previsão deve conter os 30 índices # seguintes ao último índice do histórico. A coluna `cycle` não é a chave de alinhamento.
- Uma referência incompleta permanece visualizável, mas desabilita os erros dos 30 quadros. Ausência não vira zero.
- A referência pode conter a partida inteira; a avaliação usa somente os 30 quadros correspondentes.
- Importações permanecem em memória durante a sessão. Recarregar a página as descarta. Limite de 50 MB por arquivo.
- Para DoE, importe `runs.csv` ou `configuration_summary.csv` e informe o protocolo de dados/avaliação. Cada arquivo é um conjunto independente. Todos os dez fatores do executor devem estar presentes. Execuções não concluídas são excluídas; seeds duplicadas e configurações inconsistentes são rejeitadas.
- O desvio padrão é amostral (`ddof=1`). Para uma seed, ele permanece indisponível.

## Interpretação

O erro global é a média das distâncias euclidianas da bola e l1–l11 nos 30 quadros. O erro final usa somente o último quadro. Os filtros controlam o gráfico e o campo; os indicadores globais mantêm os 12 objetos. No futuro, o time direito é mostrado na última posição observada, apenas como contexto.

As curvas usam amostras originais. A reprodução considera cadência nominal de 100 ms por quadro, ajustável; não representa o tempo de parede de interrupções da partida. A exportação PNG registra o quadro e os nomes das previsões.

Os resultados documentados do DoE têm fonte explícita e não são recalculados. Os dois protocolos (171/44 e 552/147 cenas) não devem ser comparados diretamente. A receita do ensemble usa o README principal; a pesquisa com DoE é posterior. Sem checkpoints e manifesto, a composição exata dos CSVs salvos não é atestada.

## Verificação

```bash
python -m pip install -r ../requirements.txt
npm test
npm run test:training
npm run test:e2e
```

Os testes numéricos chamam o avaliador Python original e verificam tolerância de `1e-6`. Os testes de navegador usam Playwright com Microsoft Edge no Windows (ou Chromium em outros sistemas). Para Chromium, execute `npx playwright install chromium`. Screenshots e resultados ficam em `test-results/`, ignorado pelo Git.

Os testes Python do serviço cobrem validação de parâmetros/dados, isolamento de splits, proteção de origem, cancelamento, execução única e um treino real de duas épocas em CPU com dados sintéticos temporários. Esse treino não representa resultado científico.
