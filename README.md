# RoboCup 2026 Soccer Trajectory Prediction Challenge

This repository contains data and tools for the RoboCup 2026 Soccer Trajectory
Prediction challenge.

## Baseline

Generate a first baseline submission:

```bash
python solution/generate_submission.py --input test-data --output submission
```

The default profile is `local_validation_tuned`, the best profile found so far
on the extracted local validation scenes. Use `--profile baseline` to reproduce
the first implementation.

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
