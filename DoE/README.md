# Residual MLP DoE

This experiment uses a complete two-level factorial design. With ten
hyperparameters, it evaluates `2^10 = 1024` configurations. Three fixed seeds
per configuration produce 3072 training runs.

Generate the deterministic design:

```powershell
python DoE/generate_residual_mlp_doe_design.py `
  --output .agent/doe/helios-cyrus-full-2p10x3/design.csv
```

Install the CUDA-enabled PyTorch package for the NVIDIA GPU:

```powershell
python -m pip install --upgrade --force-reinstall -r requirements-torch-cuda.txt
```

Validate the schedule without training:

```powershell
python solution/grid_search_torch_residual_mlp.py `
  --train-input .agent/external-helios-cyrus/split/train/input `
  --train-base .agent/external-helios-cyrus/split/train/template-ball-motion-k10 `
  --train-gt .agent/external-helios-cyrus/split/train/ground-truth `
  --train-heuristic .agent/external-helios-cyrus/split/train/heuristic `
  --validation-input .agent/external-helios-cyrus/split/validation/input `
  --validation-base .agent/external-helios-cyrus/split/validation/template-ball-motion-k10 `
  --validation-gt .agent/external-helios-cyrus/split/validation/ground-truth `
  --validation-heuristic .agent/external-helios-cyrus/split/validation/heuristic `
  --design-csv .agent/doe/helios-cyrus-full-2p10x3/design.csv `
  --device cuda `
  --dry-run
```

Run or resume the 3072 trainings using the same command without `--dry-run` and
with `--resume`. In DoE mode, the script fixes `alpha=0.75`, `epochs=200`,
`patience=40`, `residual_feature_mode=ball_context`, no temporal weights, and
the seeds `20260624`, `20260625`, and `20260626`. It writes `runs.csv`,
`configuration_summary.csv`, `report.md`, and `best_model.pt` beside
`design.csv`. Candidate checkpoints are retained in `.candidate_models` so a
later `--resume` can still select the best configuration after an interruption.
The DoE rejects CPU execution so that all its runs use CUDA.

Install analysis dependencies and analyse the aggregated response:

```powershell
python -m pip install -r DoE/requirements.txt

python DoE/hyperparameter_analysis.py `
  --input .agent/doe/helios-cyrus-full-2p10x3/configuration_summary.csv `
  --output-dir .agent/doe/helios-cyrus-full-2p10x3/analysis `
  --response mean_validation_error `
  --response-direction minimize `
  --factors history_frames hidden_size num_layers dropout residual_scale batch_size learning_rate weight_decay endpoint_weight mse_weight `
  --log-factors learning_rate weight_decay
```

`configuration_id`, seed-level metrics, status, and model paths remain outside
the factor list. The analysis uses only the configuration-level mean validation
error as its response.

## Three-level response-surface DoE

The local nonlinear experiment evaluates the complete `3^5` design over
`num_layers`, `hidden_size`, `dropout`, `learning_rate`, and `residual_scale`.
The other five network hyperparameters stay fixed in the best local region.
Generate its 243 deterministic configurations:

```powershell
python DoE/generate_residual_mlp_three_level_design.py `
  --output .agent/doe/helios-cyrus-three-level-3p5x3/design.csv
```

Validate the 729-run schedule without training:

```powershell
python solution/grid_search_torch_residual_mlp.py `
  --train-input .agent/external-helios-cyrus/split/train/input `
  --train-base .agent/external-helios-cyrus/split/train/template-ball-motion-k10 `
  --train-gt .agent/external-helios-cyrus/split/train/ground-truth `
  --train-heuristic .agent/external-helios-cyrus/split/train/heuristic `
  --validation-input .agent/external-helios-cyrus/split/validation/input `
  --validation-base .agent/external-helios-cyrus/split/validation/template-ball-motion-k10 `
  --validation-gt .agent/external-helios-cyrus/split/validation/ground-truth `
  --validation-heuristic .agent/external-helios-cyrus/split/validation/heuristic `
  --design-csv .agent/doe/helios-cyrus-three-level-3p5x3/design.csv `
  --doe-design-type custom `
  --doe-design-name helios-cyrus-three-level-3p5x3 `
  --seeds 20260624 20260625 20260626 `
  --device cuda `
  --dry-run
```

Run the same command without `--dry-run` and with `--resume`. It writes the
run-level result, configuration summary, report, best checkpoint, and one
checkpoint per candidate in `.candidate_models` under the experiment directory.

Analyse the initial configuration ranking using the lower mean validation error:

```powershell
python DoE/hyperparameter_analysis.py `
  --input .agent/doe/helios-cyrus-three-level-3p5x3/configuration_summary.csv `
  --output-dir .agent/doe/helios-cyrus-three-level-3p5x3/analysis-configuration `
  --response mean_validation_error `
  --response-direction minimize `
  --factors num_layers hidden_size dropout learning_rate residual_scale `
  --categorical num_layers `
  --log-factors learning_rate
```

Fit the run-level response surface. `seed` is a categorical block and does not
enter the hyperparameter ranking. The outputs compare linear and quadratic
fits, and list only statistically supported curvature and interaction terms:

```powershell
python DoE/hyperparameter_analysis.py `
  --input .agent/doe/helios-cyrus-three-level-3p5x3/runs.csv `
  --output-dir .agent/doe/helios-cyrus-three-level-3p5x3/analysis-response-surface `
  --response validation_error `
  --response-direction minimize `
  --factors num_layers hidden_size dropout learning_rate residual_scale `
  --categorical num_layers `
  --log-factors learning_rate `
  --response-surface-factors hidden_size dropout learning_rate residual_scale `
  --response-surface-categorical num_layers `
  --block-columns seed
```

Select the five lowest initial means, execute seven additional seeds, then
combine the initial and confirmation runs into the final ten-seed comparison:

```powershell
python DoE/generate_residual_mlp_three_level_confirmation.py `
  --summary .agent/doe/helios-cyrus-three-level-3p5x3/configuration_summary.csv `
  --output .agent/doe/helios-cyrus-three-level-3p5x3/confirmation/design.csv

# Run the same custom DoE command using confirmation/design.csv, seeds
# 20260627 20260628 20260629 20260630 20260701 20260702 20260703, and --resume.

python DoE/aggregate_residual_mlp_three_level_confirmation.py `
  --screening-runs .agent/doe/helios-cyrus-three-level-3p5x3/runs.csv `
  --confirmation-runs .agent/doe/helios-cyrus-three-level-3p5x3/confirmation/runs.csv `
  --output-runs .agent/doe/helios-cyrus-three-level-3p5x3/confirmation/final_runs.csv `
  --output-summary .agent/doe/helios-cyrus-three-level-3p5x3/confirmation/final_configuration_summary.csv
```
