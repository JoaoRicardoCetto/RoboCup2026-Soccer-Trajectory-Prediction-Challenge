# Baseline Solution

This folder contains the first executable baseline for the RoboCup 2026 Soccer
Trajectory Prediction challenge.

The baseline reads every `.tracking.csv` file from an input directory and writes
one matching prediction file with 30 future frames. It keeps the full tracking
schema, predicts the evaluated left-team players and ball, and fills the
remaining columns with coherent continuation values.

## Generate A Submission

```bash
python solution/generate_submission.py --input test-data --output submission
```

The default profile is `local_validation_tuned`, which is the best profile found
so far on the extracted local validation scenes. Use `--profile baseline` to
reproduce the initial heuristic.

The `example_tuned` profile is kept for reference because it performs well on
the single bundled example scene, but it is not the default because it performs
worse on the extracted 4-scene local validation split.

## Validate The Submission

```bash
python example/validate_submission.py --input test-data --submit submission
```

Generate a local markdown report:

```bash
python solution/report_results.py --input test-data --submit submission --output .agent/challenge-results.md
```

Evaluate the bundled example split:

```bash
python solution/generate_submission.py --input example/test-data --output example/baseline-generated
python solution/report_results.py --input example/test-data --submit example/baseline-generated --gt example/ground-truth
```

Extract local validation scenes from full tracking data:

```bash
python solution/create_validation_split.py --source example/ground-truth --output .agent/local-validation --report .agent/local-validation-split.md
```

Extract validation scenes directly from a downloaded CSV archive:

```bash
python solution/create_validation_split.py --archive path/to/cyrus2024-helios2024_csv.zip --output .agent/cyrus-helios-validation --report .agent/cyrus-helios-validation.md --max-files 5
```

Extract compact scenes from a large extracted dataset directory:

```bash
python solution/create_validation_split.py --source dataset --recursive --compact-input --max-files 200 --output .agent/cyrus-helios-scenes --report .agent/cyrus-helios-scenes.md
```

Split extracted scenes into train and validation sets:

```bash
python solution/split_scene_dataset.py --source .agent/cyrus-helios-scenes --output .agent/cyrus-helios-split --report .agent/cyrus-helios-split.md
```

Run curated heuristic experiments on the bundled example split:

```bash
python solution/run_experiments.py --input example/test-data --gt example/ground-truth --output .agent/heuristic-experiments.md
```

The experiment runner caches input and ground-truth dataframes during each run
so larger parameter sweeps avoid repeated parsing of the same CSV files.

Evaluate a leave-one-out nearest-template blend:

```bash
python solution/run_template_experiment.py --input .agent/local-validation/input --gt .agent/local-validation/ground-truth --output .agent/template-experiments.md
```

Evaluate template blending with a separate training library:

```bash
python solution/run_template_library_experiment.py --input .agent/cyrus-helios-split/validation/input --gt .agent/cyrus-helios-split/validation/ground-truth --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --output .agent/cyrus-helios-template-library-experiments.md
```

Generate a template-blended submission from a template library:

```bash
python solution/generate_template_submission.py --input .agent/local-validation/input --template-input .agent/local-validation/input --template-gt .agent/local-validation/ground-truth --output .agent/local-validation/template-submission --template-weight 0.25
```

Evaluate separate ball and player template weights:

```bash
python solution/run_template_library_experiment.py --input .agent/cyrus-helios-split/validation/input --gt .agent/cyrus-helios-split/validation/ground-truth --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --template-count 15 --ball-player-weights 0.75:0.80 0.80:0.80 --output .agent/cyrus-helios-template-pair-k15-experiments.md
```

Current recommended challenge submission after training on the extracted
CYRUS/HELIOS scenes:

```bash
python solution/generate_neural_ensemble_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ensemble-ball-motion-seeds20-21-22 --models .agent/neural-residual-ball-motion-k10-b075-p078.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260621.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260622.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_temporal_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-temporal-ball-motion-k10 --model .agent/torch-temporal-ball-motion-k10.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_neural_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-motion-context-k10-b075-p078 --model .agent/neural-residual-motion-context-k10-b075-p078.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-ensemble-ball-motion-seeds20-21-22 .agent/final-torch-temporal-ball-motion-k10 .agent/final-motion-context-k10-b075-p078 --weights 0.527 0.093 0.38 --output .agent/final-before-ball-context
python solution/generate_neural_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-context-k10-b075-p078 --model .agent/neural-residual-ball-context-k10-b075-p078.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-context --candidate .agent/final-ball-context-k10-b075-p078 --output .agent/final-before-torch-mlp --group ball:b:0.15 --group attacking_support:l7,l8,l9,l10,l11:0.25 --group mid_support:l2,l4,l5:0.25 --group stable_low_error:l1,l3,l6:0.10 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3 --model .agent/torch-residual-mlp-ball-context-h256-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625 --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260625.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626 --model .agent/torch-residual-mlp-ball-context-h256-l3-seed20260626.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001 --model .agent/torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submissions.py --inputs .agent/final-torch-residual-mlp-ball-context-h256-l3 .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260625 .agent/final-torch-residual-mlp-ball-context-h256-l3-seed20260626 .agent/final-torch-residual-mlp-ball-context-h256-l3-rs020-e005-m001 --weights 3 1 1 1 --output .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111
python solution/blend_submissions.py --inputs .agent/final-before-torch-mlp .agent/final-torch-residual-mlp-ball-context-h256-l3-ensemble3111 --weights 0.65 0.35 --output .agent/final-before-ball-physics
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-physics-residual-h192-l3 --model .agent/torch-ball-physics-residual-h192-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-physics --candidate .agent/final-ball-physics-residual-h192-l3 --output .agent/final-before-role-attacking-support --group ball:b:0.30 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-attacking-support-h224-l3 --model .agent/torch-role-attacking-support-h224-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-attacking-support --candidate .agent/final-role-attacking-support-h224-l3 --output .agent/final-before-role-defense-low-error --group attacking_support:l7,l8,l9,l10,l11:0.35 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-role-defense-low-error-h192-l3 --model .agent/torch-role-defense-low-error-h192-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-role-defense-low-error --candidate .agent/final-role-defense-low-error-h192-l3 --output .agent/final-before-ball-midframe-weighted --group defense_low_error:l2,l3,l4,l5,l6:0.10 --default-weight 0
python solution/generate_torch_residual_mlp_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-regime-midframe-h224-l3 --model .agent/torch-ball-regime-midframe-h224-l3.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_ball_regimes.py --input test-data --base .agent/final-before-ball-midframe-weighted --candidate .agent/final-ball-regime-midframe-h224-l3 --output .agent/final-before-ball-temporal-gru --default-weight 0.35 --weight slow:0.20 --weight default:0.45
python solution/generate_torch_temporal_submission.py --input test-data --template-input .agent/cyrus-helios-scenes/input --template-gt .agent/cyrus-helios-scenes/ground-truth --output .agent/final-ball-temporal-gru-h192-f30 --model .agent/torch-ball-temporal-gru-h192-f30.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
python solution/blend_submission_groups.py --base .agent/final-before-ball-temporal-gru --candidate .agent/final-ball-temporal-gru-h192-f30 --output submission --group ball:b:0.05 --default-weight 0
```

Train the current residual neural model:

```bash
python solution/train_neural_residual.py --train-input .agent/cyrus-helios-split/train/input --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/neural-residual-k15-b075-p080.npz --report .agent/neural-residual-k15-b075-p080-report.md --template-count 15 --template-weight 0.80 --ball-template-weight 0.75 --player-template-weight 0.80 --hidden-size 192 --epochs 300 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --history-frames 6
```

Train the current motion-aware residual neural model:

```bash
python solution/train_neural_residual.py --train-input .agent/cyrus-helios-split/train/input --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/neural-residual-ball-motion-k10-b075-p078.npz --report .agent/neural-residual-ball-motion-k10-b075-p078-report.md --template-feature-mode ball_motion --template-count 10 --template-weight 0.78 --ball-template-weight 0.75 --player-template-weight 0.78 --hidden-size 192 --epochs 300 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --history-frames 6
```

Train the ball-context residual feature candidate:

```bash
python solution/train_neural_residual.py --train-input .agent/cyrus-helios-split/train/input --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/neural-residual-ball-context-k10-b075-p078.npz --report .agent/neural-residual-ball-context-k10-b075-p078-report.md --template-feature-mode ball_motion --template-count 10 --template-weight 0.78 --ball-template-weight 0.75 --player-template-weight 0.78 --residual-feature-mode ball_context --hidden-size 192 --epochs 300 --patience 40 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --history-frames 6
```

Generate validation predictions with the residual neural model:

```bash
python solution/generate_neural_submission.py --input .agent/cyrus-helios-split/validation/input --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --output .agent/cyrus-helios-split/validation/neural-residual-ball-motion-k10-b075-p078-a090 --model .agent/neural-residual-ball-motion-k10-b075-p078.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
```

Train the second-stage ball-only residual after generating primary predictions:

```bash
python solution/train_neural_residual_from_base.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/neural-primary-ball-motion-k10-b075-p078-a090 --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/neural-primary-ball-motion-k10-b075-p078-a090 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/ball-residual-stage2-ball-motion-k10-h032.npz --report .agent/ball-residual-stage2-ball-motion-k10-h032-report.md --target-columns b_x b_y --hidden-size 32 --epochs 300 --batch-size 64 --learning-rate 0.0008 --weight-decay 0.001 --history-frames 6
```

Train a context model from precomputed base and heuristic predictions:

```bash
python solution/train_neural_residual_from_base.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/template-ball-motion-k10-b075-p078 --train-gt .agent/cyrus-helios-split/train/ground-truth --train-heuristic .agent/cyrus-helios-split/train/heuristic-submission --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/template-ball-motion-k10-b075-p078 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --validation-heuristic .agent/cyrus-helios-split/validation/heuristic-submission --model-output .agent/neural-residual-ball-context-k10-b075-p078.npz --report .agent/neural-residual-ball-context-k10-b075-p078-report.md --residual-feature-mode ball_context --hidden-size 192 --epochs 300 --patience 40 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --history-frames 6
```

Train the PyTorch deep residual MLP candidate with the same ball-context
features and a field-distance loss:

```bash
python solution/train_torch_residual_mlp_from_base.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/template-ball-motion-k10-b075-p078 --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/template-ball-motion-k10-b075-p078 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --train-heuristic .agent/cyrus-helios-split/train/heuristic-submission --validation-heuristic .agent/cyrus-helios-split/validation/heuristic-submission --residual-feature-mode ball_context --model-output .agent/torch-residual-mlp-ball-context-h256-l3.pt --report .agent/torch-residual-mlp-ball-context-h256-l3-report.md --history-frames 6 --hidden-size 256 --num-layers 3 --dropout 0.10 --residual-scale 0.18 --epochs 600 --batch-size 64 --learning-rate 0.0007 --weight-decay 0.0002 --endpoint-weight 0.10 --mse-weight 0.02 --patience 60
```

Generate validation predictions with the combined residual models:

```bash
python solution/generate_combined_neural_submission.py --input .agent/cyrus-helios-split/validation/input --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --output .agent/cyrus-helios-split/validation/combined-ball-stage2-h032-a028 --primary-model .agent/neural-residual-ball-motion-k10-b075-p078.npz --override-model .agent/ball-residual-stage2-ball-motion-k10-h032.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
```

Generate validation predictions with the current residual ensemble:

```bash
python solution/generate_neural_ensemble_submission.py --input .agent/cyrus-helios-split/validation/input --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --output .agent/cyrus-helios-split/validation/ensemble-ball-motion-seeds20-21-22 --models .agent/neural-residual-ball-motion-k10-b075-p078.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260621.npz .agent/neural-residual-ball-motion-k10-b075-p078-seed20260622.npz --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
```

Optional PyTorch temporal residual experiment:

```bash
python -m pip install -r requirements-torch.txt
python solution/train_torch_temporal_residual.py --train-input .agent/cyrus-helios-split/train/input --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/torch-temporal-ball-motion-k10.pt --report .agent/torch-temporal-ball-motion-k10-report.md --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78 --history-frames 8 --hidden-size 128 --dropout 0.10 --epochs 250 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001
```

Train the current ball-only temporal GRU candidate from a precomputed template
base:

```bash
python solution/train_torch_temporal_residual.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/template-ball-motion-k10-b075-p078 --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/template-ball-motion-k10-b075-p078 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/torch-ball-temporal-gru-h192-f30.pt --report .agent/torch-ball-temporal-gru-h192-f30-report.md --target-columns b_x b_y --history-frames 30 --hidden-size 192 --dropout 0.12 --epochs 700 --batch-size 64 --learning-rate 0.0007 --weight-decay 0.0002 --endpoint-weight 0.08 --mse-weight 0.02 --frame-weight-ranges 11-20:2.0,21-30:1.10 --patience 80 --seed 20260630 --device cpu --alphas 0,0.10,0.20,0.30,0.40,0.50,0.65,0.75,0.85,0.95,1.05
```

Optional ball-only temporal Transformer experiment:

```bash
python solution/train_torch_temporal_residual.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/template-ball-motion-k10-b075-p078 --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/template-ball-motion-k10-b075-p078 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/torch-ball-temporal-transformer-h192-l3-f30.pt --report .agent/torch-ball-temporal-transformer-h192-l3-f30-report.md --target-columns b_x b_y --history-frames 30 --model-kind transformer --hidden-size 192 --num-layers 3 --num-heads 4 --dropout 0.12 --epochs 700 --batch-size 64 --learning-rate 0.0006 --weight-decay 0.0002 --endpoint-weight 0.08 --mse-weight 0.02 --frame-weight-ranges 11-20:2.0,21-30:1.10 --patience 90 --seed 20260631 --device cpu --alphas 0,0.10,0.20,0.30,0.40,0.50,0.65,0.75,0.85,0.95,1.05
```

Optional ball-only temporal TCN experiment:

```bash
python solution/train_torch_temporal_residual.py --train-input .agent/cyrus-helios-split/train/input --train-base .agent/cyrus-helios-split/train/template-ball-motion-k10-b075-p078 --train-gt .agent/cyrus-helios-split/train/ground-truth --validation-input .agent/cyrus-helios-split/validation/input --validation-base .agent/cyrus-helios-split/validation/template-ball-motion-k10-b075-p078 --validation-gt .agent/cyrus-helios-split/validation/ground-truth --model-output .agent/torch-ball-temporal-tcn-h192-l4-f30.pt --report .agent/torch-ball-temporal-tcn-h192-l4-f30-report.md --target-columns b_x b_y --history-frames 30 --model-kind tcn --hidden-size 192 --num-layers 4 --dropout 0.12 --epochs 700 --batch-size 64 --learning-rate 0.0006 --weight-decay 0.0002 --endpoint-weight 0.08 --mse-weight 0.02 --frame-weight-ranges 11-20:2.0,21-30:1.10 --patience 90 --seed 20260632 --device cpu --alphas 0,0.10,0.20,0.30,0.40,0.50,0.65,0.75,0.85,0.95,1.05
```

Generate validation predictions with a trained PyTorch temporal residual model:

```bash
python solution/generate_torch_temporal_submission.py --input .agent/cyrus-helios-split/validation/input --template-input .agent/cyrus-helios-split/train/input --template-gt .agent/cyrus-helios-split/train/ground-truth --output .agent/cyrus-helios-split/validation/torch-temporal-ball-motion-k10 --model .agent/torch-temporal-ball-motion-k10.pt --template-feature-mode ball_motion --template-weight 0.78 --template-count 10 --ball-template-weight 0.75 --player-template-weight 0.78
```

Blend the current ensemble with the PyTorch temporal prediction for validation:

```bash
python solution/blend_submissions.py --inputs .agent/cyrus-helios-split/validation/ensemble-ball-motion-seeds20-21-22 .agent/cyrus-helios-split/validation/torch-temporal-ball-motion-k10 --weights 0.85 0.15 --output .agent/cyrus-helios-split/validation/ensemble-plus-torch-temporal-w015
```

Run a reproducible blend sweep report:

```bash
python solution/run_blend_sweep.py --base .agent/cyrus-helios-split/validation/ensemble-plus-torch-temporal-w015 --candidate .agent/cyrus-helios-split/validation/neural-residual-motion-context-k10-b075-p078 --gt .agent/cyrus-helios-split/validation/ground-truth --weights 0,0.10,0.20,0.30,0.35,0.38,0.40,0.42,0.45,0.50 --output .agent/blend-sweep-motion-context-original.md --write-best .agent/cyrus-helios-split/validation/ensemble-temporal-plus-motion-context-sweep-best
```

Run a ball/player grid sweep:

```bash
python solution/run_blend_sweep.py --base .agent/cyrus-helios-split/validation/ensemble-plus-torch-temporal-w015 --candidate .agent/cyrus-helios-split/validation/neural-residual-motion-context-k10-b075-p078 --gt .agent/cyrus-helios-split/validation/ground-truth --ball-weights 0,0.20,0.38,0.50 --player-weights 0.20,0.30,0.38,0.45,0.50 --output .agent/blend-sweep-motion-context-ball-player-original.md
```

Run a grouped object sweep:

```bash
python solution/run_blend_sweep.py --base .agent/cyrus-helios-split/validation/ensemble-plus-torch-temporal-w015 --candidate .agent/cyrus-helios-split/validation/neural-residual-motion-context-k10-b075-p078 --gt .agent/cyrus-helios-split/validation/ground-truth --group ball:b:0.20,0.30,0.38,0.50 --group attacking_support:l7,l8,l9,l10,l11:0.30,0.35,0.38,0.40,0.45 --group mid_support:l2,l4,l5:0.30,0.35,0.38,0.40 --group stable_low_error:l1,l3,l6:0.20,0.38,0.50 --default-weight 0.38 --output .agent/blend-sweep-motion-context-groups-original.md
```

Compare sweep reports across deterministic splits:

```bash
python solution/compare_blend_reports.py --report original=.agent/blend-sweep-motion-context-groups-original.md --report offset2=.agent/blend-sweep-motion-context-groups-offset2.md --output .agent/blend-sweep-motion-context-groups-comparison.md
```

Blend a candidate into a submission with fixed object groups:

```bash
python solution/blend_submission_groups.py --base submission --candidate .agent/final-ball-context-k10-b075-p078 --output submission --group ball:b:0.15 --group attacking_support:l7,l8,l9,l10,l11:0.25 --group mid_support:l2,l4,l5:0.25 --group stable_low_error:l1,l3,l6:0.10 --default-weight 0
```

The ball/player grid improved only the original split, while offset2 still
selected the global `0.38/0.38` motion-context weight. Keep the global weight
until a grouped blend improves both deterministic splits.

The promoted blend weight is `0.15` for the PyTorch temporal prediction. It
improved the original split from `2.4836` to `2.4789` and the offset2 split
from `2.4366` to `2.4287`.

Three PyTorch temporal seeds were also averaged on the original split. The
temporal-only average improved to `2.5875`, but its best blend with the primary
ensemble reached only `2.4792`, so the single temporal checkpoint remains the
recommended blend component.

The current promoted submission adds a grouped ball-context residual correction
on top of the motion-context blend, then blends in a PyTorch deep residual MLP
ensemble with weight `0.35`, followed by a ball-only physics residual
correction with ball weight `0.30`, and an attacking-support role residual
correction with `l7-l11` weight `0.35`. A conservative defensive/low-error
role residual is applied with `l2-l6` weight `0.10`, followed by a mid-frame
weighted ball-regime residual using observed ball-regime weights:
`slow=0.20`, `default=0.45`, and `0.35` for the remaining regimes. The final
step adds a ball-only temporal GRU correction at ball weight `0.05`. The final
promoted validation results are `2.4033` on the original split, `2.3743` on the
offset2 split, and `2.6533` on the conservative offset4 top-stack gate at the
same promoted temporal weight.

The ball-only temporal Transformer was tested after the GRU. It improved the
template baseline to `2.7854`, but did not beat the GRU (`2.7731`) or the
ball-regime residual (`2.7584`) as a standalone model. It was not promoted
because its best blend weight was `0.00` on both primary validation splits.

The ball-only temporal TCN was also tested. It improved the template baseline
to `2.7905`, but was weaker than the Transformer, GRU, and ball-regime
residual. It was not promoted because its best blend weight was `0.00` on the
original split and its offset2 gain was not material.

Additional motion-context seeds were tested. Seed `20260622` improved the
original split blend to `2.4414`, but did not generalize on offset2, where the
current promoted motion-context seed remained better (`2.4072` versus `2.4120`).
The PyTorch temporal component still adds a small gain after motion-context is
included, so it remains in the recommended recipe.

Catalog official RoboCup2D data archives before downloading large files:

```bash
python solution/catalog_robocup_data.py --team cyrus2024 --team helios2024 --kind csv --output .agent/robocup-data-catalog.md
```

## Approach

The current implementation is intentionally simple:

- Estimate recent object velocities from tracking positions and velocity
  columns.
- Extrapolate player positions with damped motion.
- Guide the ball toward the right-side goal because all target scenes end with
  a `goal_l` event.
- Use the latest `.event.csv` action to identify the likely left-side attacking
  focus player and gently move that player toward the goal action.
- Allow named heuristic profiles and curated parameter experiments.
- Report per-object errors when ground truth is available.
- Move attacking-half left-side support players toward plausible goal-scene
  support positions.
- Blend the heuristic trajectory with the top-k nearest trained templates,
  using separately tunable weights for ball and player columns.
- Retrieve templates with an optional conservative ball-motion feature mode that
  adds recent ball velocity and direction to the original position context.
- Train a NumPy residual MLP on top of the template prediction and apply the
  learned correction only after validating the residual blend strength.
- Optionally apply a second-stage ball-only residual model on top of the primary
  residual model.
- Average multiple residual MLP seeds when validation confirms that the ensemble
  improves across deterministic splits.
- Keep an optional PyTorch GRU residual experiment available for testing a
  temporal model that predicts per-frame correction sequences.
- Train an optional motion-context residual model that receives the usual base
  trajectory plus template/heuristic disagreement, recent velocity, and recent
  acceleration features.
- Train an optional ball-context residual model that adds ball-specific motion,
  future path, goal-approach, and template/heuristic disagreement summaries.
- Train an optional PyTorch deep residual MLP on the same engineered features
  with a field-distance loss closer to the official metric.
- Train an optional ball-only physics residual model that adds simulated ball
  paths, decay candidates, boundary interaction features, and ball-only target
  columns.
- Train optional role-specialized residual models for object groups with
  different behavior, starting with attacking support players `l7-l11`.
- Use reproducible blend sweep reports to tune global and ball/player-specific
  component weights.
- Catalog official RoboCup2D data archives so larger template libraries can be
  selected deliberately before downloading multi-GB files.

This is a starting point for model work, not a final competitive solution.
