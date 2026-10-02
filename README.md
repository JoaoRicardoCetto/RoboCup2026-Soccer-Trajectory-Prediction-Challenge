# RoboCup 2026 Soccer Trajectory Prediction Challenge

This repository contains data and tools for the RoboCup 2026 Soccer Trajectory
Prediction challenge.

## Interface web

O **Trajectory Lab** reúne visualização de trajetórias, comparação de previsões,
experimentos e treinamento local do MLP residual.

Veja o [guia de instalação e inicialização da interface](dashboard/README.md)
para requisitos, ambiente virtual, uso sem treinamento e solução de problemas.

Início rápido, a partir da raiz deste repositório, com Node.js 22.12+ e Python 3.10+:

```bash
cd dashboard
npm ci
python -m pip install -r ../requirements.txt -r ../requirements-torch.txt
npm run dev
```

Abra o endereço informado pelo Vite (normalmente `http://127.0.0.1:5173`).
O comando inicia a interface e o serviço Python de treinamento. Mantenha o
terminal aberto; use `Ctrl+C` para encerrar. Dados de treinamento precisam ser
configurados na aba **Treinamento**; abrir o painel não inicia nenhum treino.

## Baseline

Generate the current recommended submission:

```bash
python solution/generate_neural_ensemble_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ensemble-ball-motion-seeds20-21-22 --models .agent/neural-residual-ball-motion-k10-b075-p078.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260621.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260622.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_temporal_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-temporal-ball-motion-k10 --model .agent/torch-temporal-ball-motion-k10.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_neural_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-motion-context-k10-b075-p078 --model .agent/neural-residual-motion-context-k10-b075-p078.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-ensemble-ball-motion-seeds20-21-22 .agent/final-torch-temporal-ball-motion-k10 .agent/final-motion-context-k10-b075-p078 --weights 0.527 0.093 0.38 --output .agent/final-before-ball-context
python solution/generate_neural_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-context-k10-b075-p078 --model .agent/neural-residual-ball-context-k10-b075-p078.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-context --candidate .agent/final-ball-context-k10-b075-p078 --output .agent/final-before-torch-mlp --group ball:b:0.15 --group attacking_support:l7,l8,l9,l10,l11:0.25 --group mid_support:l2,l4,l5:0.25 --group stable_low_error:l1,l3,l6:0.10 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-augmented --model .agent/torch-residual-mlp-ball-context-h256-l3-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625-augmented --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260625-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626-augmented --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260626-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001-augmented --model .agent/torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-torch-residual-mlp-ball-context-h256-l3-augmented .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625-augmented .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626-augmented .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001-augmented --weights 3 1 1 1 --output .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111-fullaugmented
python solution/blend_submissions.py --inputs .agent/final-before-torch-mlp .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111-fullaugmented --weights 0.82 0.18 --output .agent/final-before-ball-physics-fullaugmented
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-physics-residual-h192-l3-augmented --model .agent/torch-ball-physics-residual-h192-l3-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-physics-fullaugmented --candidate .agent/final-ball-physics-residual-h192-l3-augmented --output .agent/final-before-role-attacking-support-physicsupgraded --group ball:b:0.20 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-attacking-support-h224-l3-augmented --model .agent/torch-role-attacking-support-h224-l3-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-attacking-support-physicsupgraded --candidate .agent/final-role-attacking-support-h224-l3-augmented --output .agent/final-before-role-defense-low-error-roleupgraded --group attacking_support:l7,l8,l9,l10,l11:0.20 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-defense-low-error-h192-l3-augmented --model .agent/torch-role-defense-low-error-h192-l3-augmented-production.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-defense-low-error-roleupgraded --candidate .agent/final-role-defense-low-error-h192-l3-augmented --output submission --group defense_low_error:l2,l3,l4,l5,l6:0.50 --default-weight 0
```

This blends the primary NumPy residual ensemble, a weak PyTorch temporal
correction, a motion-context residual model, and a weak grouped ball-context
residual correction. It then applies a PyTorch deep residual MLP ensemble
trained with the ball-context feature set and field-distance loss, followed by
a ball-only physics residual correction, a role-specialized attacking-support
correction, and a defensive/low-error role residual for `l2-l6` (applied last).
The blend weights above were re-optimized on the clean splits after all models
were retrained (see `.agent/blend-retune-experiment.md`): the ball-regime
mid-frame and ball-only temporal-GRU stages, which earlier appeared in the
recipe, were dropped because their optimal blend weight fell to zero once the
upstream ball handling improved, and the defensive role weight rose from `0.10`
to `0.50`. The simple baseline is still available with
`python solution/generate_submission.py --input test-data --output submission`.

All four `ball_context` ensemble members (the base `h256-l3` model and its
three seed/hyperparameter variants) were retrained on a curated pool of
`3667` scenes (the full `914`-scene CYRUS-vs-HELIOS2024 library, `884`
mirrored own-matchup scenes, and real matches of each team against two
distribution-matched opponents). The base model's improvement was
confirmed on two independent splits (`-0.1058`, `-0.1301`) before
promotion; the three seed variants were only checked for individual
training health, not re-confirmed with the same two-split rigor (each
carries `1/6` ensemble weight versus the base model's `3/6`). See
`.agent/production-augmentation-report.md` for the full data recipe,
validation evidence, and this caveat.

When ground truth is available, the report command also includes per-object
errors to guide the next tuning step.

Validate the generated files:

```bash
python example/validate_submission.py --input test-data --submit submission
```

Create a markdown report:

```bash
python solution/report_results.py --input test-data --submit submission --output .agent/challenge-results.md
```

The baseline implementation lives in `solution/`.
