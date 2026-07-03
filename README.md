# RoboCup 2026 Soccer Trajectory Prediction Challenge

This repository contains data and tools for the RoboCup 2026 Soccer Trajectory
Prediction challenge.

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
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625 --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260625.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626 --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260626.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001 --model .agent/torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-torch-residual-mlp-ball-context-h256-l3-augmented .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625 .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626 .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001 --weights 3 1 1 1 --output .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111-augmented
python solution/blend_submissions.py --inputs .agent/final-before-torch-mlp .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111-augmented --weights 0.65 0.35 --output .agent/final-before-ball-physics-augmented
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-physics-residual-h192-l3 --model .agent/torch-ball-physics-residual-h192-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-physics-augmented --candidate .agent/final-ball-physics-residual-h192-l3 --output .agent/final-before-role-attacking-support-augmented --group ball:b:0.30 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-attacking-support-h224-l3 --model .agent/torch-role-attacking-support-h224-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-attacking-support-augmented --candidate .agent/final-role-attacking-support-h224-l3 --output .agent/final-before-role-defense-low-error-augmented --group attacking_support:l7,l8,l9,l10,l11:0.35 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-defense-low-error-h192-l3 --model .agent/torch-role-defense-low-error-h192-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-defense-low-error-augmented --candidate .agent/final-role-defense-low-error-h192-l3 --output .agent/final-before-ball-midframe-weighted-augmented --group defense_low_error:l2,l3,l4,l5,l6:0.10 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-regime-midframe-h224-l3 --model .agent/torch-ball-regime-midframe-h224-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_ball_regimes.py --input test-data --base .agent/final-before-ball-midframe-weighted-augmented --candidate .agent/final-ball-regime-midframe-h224-l3 --output .agent/final-before-ball-temporal-gru-augmented --default-weight 0.35 --weight slow:0.20 --weight default:0.45
python solution/generate_torch_temporal_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-temporal-gru-h192-f30 --model .agent/torch-ball-temporal-gru-h192-f30.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-temporal-gru-augmented --candidate .agent/final-ball-temporal-gru-h192-f30 --output submission --group ball:b:0.05 --default-weight 0
```

This blends the primary NumPy residual ensemble, a weak PyTorch temporal
correction, a motion-context residual model, and a weak grouped ball-context
residual correction. It then applies a PyTorch deep residual MLP ensemble
trained with the ball-context feature set and field-distance loss, followed by
a ball-only physics residual correction and a role-specialized attacking-support
correction. A conservative defensive/low-error role residual is applied last
for `l2-l6`, followed by a ball-regime mid-frame correction with input-regime
weights for the ball. The last step adds a very small ball-only temporal GRU
correction trained on the full 30-frame history. The simple baseline is still
available with
`python solution/generate_submission.py --input test-data --output submission`.

The base `ball_context` ensemble member
(`.agent/torch-residual-mlp-ball-context-h256-l3-augmented-production.pt`)
was retrained on a curated pool of `3667` scenes (the full `914`-scene
CYRUS-vs-HELIOS2024 library, `884` mirrored own-matchup scenes, and real
matches of each team against two distribution-matched opponents), which
measured a large, two-split-confirmed local improvement over the previous
`731`-scene model. See `.agent/production-augmentation-report.md` for the
full data recipe, validation evidence, and caveats (only this one ensemble
member was retrained; the three seed variants still use the older,
smaller-data model).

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
