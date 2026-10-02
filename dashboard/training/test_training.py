import csv
import json
import math
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from config import COLUMNS, arguments, normalize, validate_data
from server import Runs, make_handler


def fixture(folder):
    raw = {
        "name": "Teste sintético",
        "protocol": "Fixture independente, não resultado científico",
        "feature_mode": "standard",
        "epochs": 2,
        "history_frames": 3,
        "hidden_size": 8,
        "num_layers": 1,
        "batch_size": 1,
        "device": "cpu",
        "alphas": "0,0.75",
    }
    for split, offset in (("train", 1), ("validation", 2)):
        for kind in ("input", "base", "gt"):
            directory = folder / split / kind
            directory.mkdir(parents=True)
            raw[f"{split}_{kind}"] = str(directory)
            with (directory / f"{split}.tracking.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(["#", "cycle", *COLUMNS])
                for index in (range(1, 7) if kind == "input" else range(7, 37)):
                    writer.writerow(
                        [
                            index,
                            index + 99,
                            *[
                                offset + index / 100 + (0.1 if kind == "gt" else 0)
                                for _ in COLUMNS
                            ],
                        ]
                    )
    return raw


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.raw = fixture(self.folder)

    def test_valid_and_parameter_mapping(self):
        config = normalize(self.raw)
        self.assertEqual(validate_data(config)["counts"], {"train": 1, "validation": 1})
        args = arguments(config, self.folder / "output")
        self.assertIn("--hidden-size", args)
        self.assertEqual(args[args.index("--hidden-size") + 1], "8")
        self.assertEqual(args[-24:], COLUMNS)

    def test_progress_preserves_training_and_early_stop(self):
        from stp_baseline.neural_residual import build_residual_dataset
        from stp_baseline.torch_residual_mlp import train_torch_residual_mlp

        datasets = [
            build_residual_dataset(
                input_dir=Path(self.raw[f"{split}_input"]),
                base_dir=Path(self.raw[f"{split}_base"]),
                gt_dir=Path(self.raw[f"{split}_gt"]),
                history_frames=3,
            )
            for split in ("train", "validation")
        ]
        kwargs = {
            "train_dataset": datasets[0],
            "validation_dataset": datasets[1],
            "hidden_size": 8,
            "num_layers": 1,
            "dropout": 0,
            "residual_scale": 0.18,
            "epochs": 10,
            "batch_size": 1,
            "learning_rate": 0,
            "weight_decay": 0,
            "endpoint_weight": 0.1,
            "mse_weight": 0.02,
            "frame_weights": None,
            "patience": 1,
            "seed": 42,
            "device_name": "cpu",
        }
        _, plain, _ = train_torch_residual_mlp(**kwargs)
        events = []
        _, monitored, _ = train_torch_residual_mlp(
            **kwargs, progress_callback=events.append
        )
        self.assertEqual(plain, monitored)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[-1]["best_epoch"], 1)

    def test_invalid_parameters(self):
        for key, value in [
            ("epochs", 0),
            ("epochs", 1.5),
            ("learning_rate", math.nan),
            ("dropout", True),
            ("alphas", "0.5"),
            ("alphas", "0,nan"),
            ("device", "cuda; echo bad"),
            ("hidden_size", 999999),
            ("feature_mode", "missing"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                normalize({**self.raw, key: value})

    def test_missing_heuristics_and_paths(self):
        with self.assertRaisesRegex(ValueError, "heuristic"):
            normalize({**self.raw, "feature_mode": "ball_context"})
        with self.assertRaisesRegex(ValueError, "diretório"):
            normalize({**self.raw, "train_input": "does-not-exist"})

    def test_incomplete_truth(self):
        file = Path(self.raw["train_gt"]) / "train.tracking.csv"
        file.write_text("\n".join(file.read_text().splitlines()[:-1]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "30 índices"):
            validate_data(normalize(self.raw))

    def test_duplicate_and_nonfinite_data(self):
        file = Path(self.raw["train_base"]) / "train.tracking.csv"
        original = file.read_text()
        rows = original.splitlines()
        rows[-1] = rows[-2]
        file.write_text("\n".join(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicados"):
            validate_data(normalize(self.raw))
        file.write_text(original.replace("1.07", "nan", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "inválidos"):
            validate_data(normalize(self.raw))

    def test_split_overlap_even_when_renamed(self):
        train = Path(self.raw["train_input"]) / "train.tracking.csv"
        validation = Path(self.raw["validation_input"]) / "validation.tracking.csv"
        validation.write_bytes(train.read_bytes())
        with self.assertRaisesRegex(ValueError, "repetidas"):
            validate_data(normalize(self.raw))


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.raw = fixture(self.folder / "data")
        with patch("server.environment", return_value={"torch": "test", "cuda": False}):
            self.runs = Runs(self.folder / "runs")
        self.addCleanup(self.runs.close)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.runs, "http://127.0.0.1:5173")
        )
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, path, payload=None, origin="http://127.0.0.1:5173"):
        request = urllib.request.Request(
            self.url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Origin": origin, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def test_origin_guard_and_validation(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/training/runs", self.raw, "https://untrusted.example")
        self.assertEqual(caught.exception.code, 403)
        self.assertEqual(
            self.request("/api/training/validate", self.raw)["counts"]["train"], 1
        )
        with self.assertRaises(urllib.error.HTTPError):
            self.request("/api/training/runs", {**self.raw, "device": "cuda"})

    def test_actual_training_artifacts_and_history(self):
        item = self.request("/api/training/runs", self.raw)
        identifier = item["id"]
        deadline = time.monotonic() + 90
        while (
            self.runs.items[identifier]["status"] == "running"
            and time.monotonic() < deadline
        ):
            time.sleep(0.2)
        detail = self.request(f"/api/training/runs/{identifier}")
        self.assertEqual(detail["status"], "completed", detail.get("log"))
        self.assertEqual(len(detail["progress"]), 2)
        self.assertIn("model.pt", detail["artifacts"])
        self.assertIn("report.md", detail["artifacts"])
        self.assertEqual(detail["progress"][-1]["device"], "cpu")
        with urllib.request.urlopen(
            self.url + f"/api/training/runs/{identifier}/files/model.pt"
        ) as response:
            self.assertGreater(len(response.read()), 1000)
        with patch("server.environment", return_value={"torch": "test", "cuda": False}):
            restored = Runs(self.runs.folder)
        self.assertEqual(restored.items[identifier]["status"], "completed")

    def test_cancel_and_single_run(self):
        item = self.request("/api/training/runs", {**self.raw, "epochs": 5000})
        with self.assertRaises(urllib.error.HTTPError):
            self.request("/api/training/runs", self.raw)
        self.request(f"/api/training/runs/{item['id']}/cancel", {})
        self.assertEqual(self.runs.items[item["id"]]["status"], "cancelled")
        with self.assertRaises(urllib.error.HTTPError):
            self.request(f"/api/training/runs/{item['id']}/files/model.pt")

    def test_worker_exits_when_parent_pipe_closes(self):
        item = self.runs.start({**self.raw, "epochs": 5000, "patience": 0})
        child = self.runs.processes[item["id"]]
        child.stdin.close()
        self.assertEqual(child.wait(timeout=15), 130)


if __name__ == "__main__":
    unittest.main()
