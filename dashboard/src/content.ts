export const STAGES = [
  {
    id: "physical",
    label: "Estimativa física",
    short: "Movimento recente",
    input: "Posições e velocidades observadas",
    output: "Trajetória inicial de 30 quadros",
    detail:
      "A heurística continua o movimento recente com decaimento de velocidade, limites de campo e contexto do gol. É a referência inicial para comparar soluções mais complexas.",
    formula: "posição futura ≈ posição atual + movimento acumulado",
  },
  {
    id: "templates",
    label: "Jogadas semelhantes",
    short: "Biblioteca de templates",
    input: "Histórico + cenas de referência",
    output: "Previsão-base por similaridade",
    detail:
      "Seleciona dez cenas semelhantes usando ball_motion. Combina a continuação histórica com a estimativa física, com pesos de template de 0,75 para a bola e 0,78 para jogadores.",
    formula: "base = (1 − peso) × heurística + peso × template",
  },
  {
    id: "residual",
    label: "Correções residuais",
    short: "Ensemble + contexto",
    input: "Histórico + previsão-base",
    output: "Correção geral e de movimento",
    detail:
      "Combina três MLPs NumPy inicializados com sementes diferentes, uma correção temporal PyTorch e um residual motion_context. Na mistura principal, os pesos dos três ramos são 0,527, 0,093 e 0,38.",
    formula: "previsão = base + α × correção aprendida",
  },
  {
    id: "ball-context",
    label: "Contexto da bola",
    short: "Correção por grupos",
    input: "Bola, movimento e desacordo entre previsões",
    output: "Trajetória ajustada por objeto",
    detail:
      "O residual ball_context entra com pesos diferentes: 0,15 na bola, 0,25 em l7–l11 e l2/l4/l5, e 0,10 em l1/l3/l6. Esses grupos pertencem à receita documentada, não a posições inferidas em campo.",
    formula:
      "nova trajetória = (1 − peso do grupo) × anterior + peso do grupo × candidata",
  },
  {
    id: "torch-mlp",
    label: "MLP profundo",
    short: "Quatro modelos PyTorch",
    input: "Features ball_context e previsão-base",
    output: "Ensemble residual especializado",
    detail:
      "Quatro variantes do MLP são combinadas na proporção 3:1:1:1. Esse resultado entra com peso 0,18 sobre a etapa anterior. Os treinos usam um conjunto ampliado de 3.667 cenas, segundo o README.",
    formula: "0,82 × etapa anterior + 0,18 × ensemble MLP",
  },
  {
    id: "ball-physics",
    label: "Física da bola",
    short: "Ajuste dedicado",
    input: "Contexto físico da bola",
    output: "Correção apenas da bola",
    detail:
      "Um MLP residual com features físicas refina a bola com peso 0,20. As coordenadas dos jogadores permanecem na previsão da etapa anterior.",
    formula: "bola = 0,80 × anterior + 0,20 × candidata física",
  },
  {
    id: "roles",
    label: "Papéis dos jogadores",
    short: "Apoio e defesa",
    input: "Trajetórias e contexto por grupo",
    output: "Resultado final da receita",
    detail:
      "O modelo de apoio ajusta l7–l11 com peso 0,20. Por último, o residual defensivo ajusta l2–l6 com peso 0,50. Os estágios ball-regime e ball-only temporal-GRU foram retirados dessa receita.",
    formula: "apoio: peso 0,20 · defesa: peso 0,50",
  },
  {
    id: "submission",
    label: "Submissão salva",
    short: "Quatro cenas disponíveis",
    input: "Arquivos CSV salvos no repositório",
    output: "30 quadros previstos por cena",
    detail:
      "Os arquivos em submission estão disponíveis para reprodução. A origem do arquivo e seu SHA-256 são preservados. Sem manifesto dos checkpoints, o painel não reconstrói nem comprova a participação individual de cada modelo nesses CSVs.",
    formula: "histórico observado → 30 quadros futuros",
  },
  {
    id: "doe",
    label: "Pesquisa com DoE",
    short: "Etapa posterior",
    input: "MLP residual + protocolo fixo de validação",
    output: "Configuração confirmada em dez sementes",
    detail:
      "Investiga hiperparâmetros do MLP residual sobre previsões-base pré-calculadas. Combina busca em grade, desenho fatorial, refinamento local e confirmação com sementes adicionais. É uma linha posterior de pesquisa, separada da receita do ensemble.",
    formula:
      "seleção: menor erro médio entre sementes, dentro do mesmo protocolo",
  },
];
export const DOCUMENTED = [
  {
    name: "Busca em grade",
    protocol: "171 treino / 44 validação",
    scale: "12 + 27 configurações",
    seeds: 3,
    mean: 3.082609,
    std: 0.014803,
    note: "Confirmação da configuração; protocolo inicial.",
  },
  {
    name: "DoE de dois níveis",
    protocol: "HELIOS–CYRUS · 552 / 147",
    scale: "1.024 configurações · 3.072 treinos",
    seeds: 3,
    mean: 2.372409,
    std: 0.004621,
    note: "doe-0384 · menor média na triagem.",
  },
  {
    name: "Refinamento local",
    protocol: "HELIOS–CYRUS · 552 / 147",
    scale: "25 configurações · 75 treinos",
    seeds: 3,
    mean: 2.366408,
    std: 0.002082,
    note: "refine-006 · desenho composto central.",
  },
  {
    name: "DoE de três níveis",
    protocol: "HELIOS–CYRUS · 552 / 147",
    scale: "243 configurações · 729 treinos",
    seeds: 3,
    mean: 2.361179,
    std: 0.002227,
    note: "three-level-152 · triagem, não seleção final.",
  },
  {
    name: "Confirmação final",
    protocol: "HELIOS–CYRUS · 552 / 147",
    scale: "5 candidatas · 35 treinos adicionais",
    seeds: 10,
    mean: 2.36489,
    std: 0.012621,
    note: "three-level-162 · média das 3 + 7 sementes.",
  },
];
