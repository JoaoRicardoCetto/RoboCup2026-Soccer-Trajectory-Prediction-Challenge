from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "solution"))
SCHEMA = json.loads(Path(__file__).with_name("schema.json").read_text(encoding="utf-8"))
MODES = (
    "standard",
    "motion_context",
    "ball_context",
    "ball_physics_context",
    "ball_regime_context",
)
PATHS = [
    f"{split}_{kind}"
    for split in ("train", "validation")
    for kind in ("input", "base", "gt", "heuristic")
]
COLUMNS = [
    f"{obj}_{axis}"
    for obj in ["b", *[f"l{i}" for i in range(1, 12)]]
    for axis in ("x", "y")
]
TARGETS = {
    "all": COLUMNS,
    "ball": COLUMNS[:2],
    "defense": [f"l{i}_{a}" for i in range(2, 7) for a in ("x", "y")],
    "support": [f"l{i}_{a}" for i in range(7, 12) for a in ("x", "y")],
}


def normalize(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise TypeError("Configuração inválida.")
    result = {}
    for key, spec in SCHEMA.items():
        value = raw.get(key, spec["default"])
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{spec['label']}: informe um número finito.")
        if not spec["min"] <= value <= spec["max"] or (
            spec["step"] == 1 and int(value) != value
        ):
            raise ValueError(f"{spec['label']}: valor fora dos limites.")
        result[key] = int(value) if spec["step"] == 1 else float(value)
    for key, default, choices in [
        ("feature_mode", "ball_context", MODES),
        ("device", "auto", ("auto", "cpu", "cuda")),
        ("target", "all", TARGETS),
    ]:
        value = raw.get(key, default)
        if value not in choices:
            raise ValueError(f"{key}: opção inválida.")
        result[key] = value
    for key in ("name", "protocol"):
        value = raw.get(key, "")
        if not isinstance(value, str) or not value.strip() or len(value) > 200:
            raise ValueError(f"Informe {key} (até 200 caracteres).")
        result[key] = value.strip()
    alphas = raw.get("alphas", "0,0.15,0.25,0.35,0.5,0.65,0.75,0.85,0.95,1.05")
    try:
        values = [float(x.strip()) for x in alphas.split(",")]
        if (
            len(values) > 30
            or 0 not in values
            or any(not math.isfinite(x) or x < 0 or x > 3 for x in values)
        ):
            raise ValueError()
    except (ValueError, AttributeError):
        raise ValueError(
            "Alphas: até 30 valores entre 0 e 3, incluindo 0 (baseline)."
        ) from None
    result["alphas"] = ",".join(str(x) for x in sorted(set(values)))
    for key in PATHS:
        value = raw.get(key, "")
        if not isinstance(value, str):
            raise TypeError(f"{key}: diretório inválido.")
        if key.endswith("heuristic") and result["feature_mode"] == "standard":
            continue
        path = Path(value.strip()).expanduser()
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        if not value.strip() or not path.is_dir():
            raise ValueError(f"{key}: diretório não encontrado.")
        result[key] = str(path)
    return result


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"#", *COLUMNS}.issubset(fields):
            raise ValueError(f"{path.name}: colunas ausentes ou duplicadas.")
        ids = []
        digest = hashlib.sha256()
        for row in reader:
            try:
                index = float(row["#"])
                coordinates = [float(row[col]) for col in COLUMNS]
                if (
                    not math.isfinite(index)
                    or not index.is_integer()
                    or any(not math.isfinite(x) for x in coordinates)
                ):
                    raise ValueError()
                ids.append(int(index))
                digest.update(json.dumps([index, coordinates]).encode())
            except (ValueError, TypeError):
                raise ValueError(
                    f"{path.name}: índice ou coordenadas inválidos."
                ) from None
        if not ids or any(b != a + 1 for a, b in pairwise(ids)):
            raise ValueError(
                f"{path.name}: histórico vazio, índices duplicados ou descontínuos."
            )
        return ids, digest.hexdigest()


def validate_data(config: dict) -> dict:
    counts, fingerprints, names = {}, {}, {}
    for split in ("train", "validation"):
        inputs = sorted(Path(config[f"{split}_input"]).glob("*.tracking.csv"))
        if not inputs:
            raise ValueError(f"{split}: nenhum arquivo .tracking.csv encontrado.")
        names[split] = {file.name for file in inputs}
        fingerprints[split] = set()
        for file in inputs:
            ids, fingerprint = read_rows(file)
            if len(ids) < config["history_frames"]:
                raise ValueError(f"{file.name}: histórico menor que history_frames.")
            fingerprints[split].add(fingerprint)
            expected = list(range(ids[-1] + 1, ids[-1] + 31))
            for kind in ("base", "gt", "heuristic"):
                key = f"{split}_{kind}"
                if key not in config:
                    continue
                counterpart = Path(config[key]) / file.name
                if not counterpart.is_file():
                    raise ValueError(f"{key}: falta {file.name}.")
                future, _ = read_rows(counterpart)
                if future != expected:
                    raise ValueError(
                        f"{key}/{file.name}: requer exatamente os 30 índices após o histórico; recorte referências completas."
                    )
        counts[split] = len(inputs)
    if (
        names["train"] & names["validation"]
        or fingerprints["train"] & fingerprints["validation"]
    ):
        raise ValueError(
            "Há cenas repetidas entre treino e validação (nome ou histórico idêntico)."
        )
    return {
        "counts": counts,
        "warning": "Confirme também a separação por partida/adversário; nomes distintos não garantem independência.",
    }


def arguments(config: dict, output: Path) -> list[str]:
    args = []
    for key in [*SCHEMA, *PATHS]:
        if key in config:
            args.extend(["--" + key.replace("_", "-"), str(config[key])])
    args.extend(
        [
            "--residual-feature-mode",
            config["feature_mode"],
            "--device",
            config["device"],
            "--alphas",
            config["alphas"],
            "--model-output",
            str(output / "model.pt"),
            "--report",
            str(output / "report.md"),
            "--target-columns",
            *TARGETS[config["target"]],
        ]
    )
    return args
