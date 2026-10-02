import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "solution"))
from stp_baseline.evaluation import compute_scene_score

name = "HELIOS2024_4-vs-Mars_0.tracking.csv"
truth = pd.read_csv(root / "example/ground-truth" / name, index_col="#")
results = {}
for folder in ("baseline-generated", "submission"):
    prediction = pd.read_csv(root / "example" / folder / name, index_col="#")
    results[folder] = asdict(compute_scene_score(name, prediction, truth))
print(json.dumps(results))
