# RoboCup 2026 Soccer Trajectory Prediction Challenge

This repository contains data and tools for the RoboCup 2026 Soccer Trajectory
Prediction challenge.

## Baseline

Generate the current recommended submission:

```bash
python solution/generate_neural_ensemble_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ensemble-ball-motion-seeds20-21-22 --models .agent/neural-residual-ball-motion-k10-b075-p078.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260621.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260622.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_temporal_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-temporal-ball-motion-k10 --model .agent/torch-temporal-ball-motion-k10.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-ensemble-ball-motion-seeds20-21-22 .agent/final-torch-temporal-ball-motion-k10 --weights 0.85 0.15 --output submission
```

This blends the primary NumPy residual ensemble with a weak PyTorch temporal
residual correction. The simple baseline is still available with
`python solution/generate_submission.py --input test-data --output submission`.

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
