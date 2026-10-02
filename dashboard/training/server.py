from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from config import ROOT, normalize, validate_data


def now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "root": str(ROOT),
        "torch": None,
        "cuda": False,
        "gpu": None,
    }
    try:
        import pandas  # noqa: F401
        import torch

        info.update(torch=torch.__version__, cuda=torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except (ImportError, OSError, RuntimeError, AssertionError) as error:
        info["error"] = str(error)
    return info


class Runs:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.items, self.processes = {}, {}
        self.environment = environment()
        for path in folder.glob("*/run.json"):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                if item["status"] == "running":
                    item.update(status="interrupted", finished=now())
                self.items[item["id"]] = item
                self.save(item)
            except (ValueError, KeyError, OSError):
                continue

    def save(self, item):
        folder = self.folder / item["id"]
        temporary = folder / "run.tmp"
        temporary.write_text(
            json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(folder / "run.json")

    def checked(self, raw):
        config = normalize(raw)
        if not self.environment["torch"] or self.environment.get("error"):
            raise ValueError(
                "Dependências indisponíveis. Instale requirements-torch.txt no Python do serviço."
            )
        if config["device"] == "cuda" and not self.environment["cuda"]:
            raise ValueError(
                "CUDA indisponível neste Python. Selecione CPU ou automático."
            )
        return config, validate_data(config)

    def start(self, raw):
        with self.lock:
            if any(item["status"] == "running" for item in self.items.values()):
                raise ValueError(
                    "Já existe um treinamento em execução. Aguarde ou cancele-o."
                )
            config, validation = self.checked(raw)
            identifier = uuid.uuid4().hex
            folder = self.folder / identifier
            folder.mkdir()
            (folder / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            item = {
                "id": identifier,
                "name": config["name"],
                "protocol": config["protocol"],
                "status": "running",
                "created": now(),
                "finished": None,
                "config": config,
                "validation": validation,
            }
            self.items[identifier] = item
            self.save(item)
            try:
                with (folder / "training.log").open("wb") as log:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).with_name("worker.py")),
                            str(folder),
                        ],
                        cwd=ROOT,
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                self.processes[identifier] = child
                threading.Thread(
                    target=self.monitor, args=(identifier, child), daemon=True
                ).start()
            except OSError as error:
                item.update(status="failed", error=str(error), finished=now())
                self.save(item)
            return dict(item)

    def monitor(self, identifier, child):
        code = child.wait()
        if child.stdin:
            child.stdin.close()
        with self.lock:
            item = self.items[identifier]
            if item["status"] == "running":
                item.update(
                    status="completed" if code == 0 else "failed",
                    finished=now(),
                    exit_code=code,
                )
                self.save(item)
            self.processes.pop(identifier, None)

    def cancel(self, identifier):
        with self.lock:
            item = self.items[identifier]
            child = self.processes.get(identifier)
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
                item.update(status="cancelled", finished=now())
                self.save(item)
            return dict(item)

    def detail(self, identifier):
        with self.lock:
            item = dict(self.items[identifier])
        folder = self.folder / identifier
        events = []
        progress = folder / "progress.jsonl"
        if progress.exists():
            for line in progress.read_text(encoding="utf-8").splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass  # A worker may still be writing the last line.
        log = folder / "training.log"
        if log.exists():
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 32000))
                item["log"] = handle.read().decode("utf-8", errors="replace")
        item["progress"] = events
        item["artifacts"] = [
            name
            for name in (
                "config.json",
                "training.log",
                "progress.jsonl",
                "report.md",
                "model.pt",
            )
            if (folder / name).is_file()
            and (name != "model.pt" or item["status"] == "completed")
        ]
        return item

    def close(self):
        for identifier in list(self.processes):
            self.cancel(identifier)


def make_handler(runs: Runs, origin: str):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def dispatch(self):
            allowed_hosts = {
                f"127.0.0.1:{self.server.server_port}",
                urlparse(origin).netloc,
            }
            if (
                self.headers.get("Host") not in allowed_hosts
                or self.headers.get("Origin", origin) != origin
            ):
                return self.send_json(403, {"error": "Origem não autorizada."})
            if self.command == "POST" and self.headers.get("Origin") != origin:
                return self.send_json(403, {"error": "Origin obrigatório."})
            path = urlparse(self.path).path
            try:
                if self.command == "GET" and path == "/api/training":
                    with runs.lock:
                        listing = [
                            {
                                key: item[key]
                                for key in (
                                    "id",
                                    "name",
                                    "protocol",
                                    "status",
                                    "created",
                                )
                            }
                            for item in runs.items.values()
                        ]
                    return self.send_json(
                        200,
                        {
                            "environment": runs.environment,
                            "runs": sorted(
                                listing, key=lambda item: item["created"], reverse=True
                            ),
                        },
                    )
                match = re.fullmatch(
                    r"/api/training/runs/([a-f0-9]{32})(?:/(cancel|files/([a-z.]+)))?",
                    path,
                )
                if match and match[1] in runs.items:
                    identifier, action, filename = match.groups()
                    if self.command == "GET" and not action:
                        return self.send_json(200, runs.detail(identifier))
                    if self.command == "POST" and action == "cancel":
                        return self.send_json(200, runs.cancel(identifier))
                    if self.command == "GET" and filename:
                        if filename not in runs.detail(identifier)["artifacts"]:
                            return self.send_json(
                                404, {"error": "Artefato indisponível."}
                            )
                        file = runs.folder / identifier / filename
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header(
                            "Content-Disposition", f'attachment; filename="{filename}"'
                        )
                        self.send_header("Content-Length", str(file.stat().st_size))
                        self.end_headers()
                        with file.open("rb") as handle:
                            while chunk := handle.read(65536):
                                self.wfile.write(chunk)
                        return
                if self.command == "POST" and path in (
                    "/api/training/validate",
                    "/api/training/runs",
                ):
                    if not self.headers.get("Content-Type", "").startswith(
                        "application/json"
                    ):
                        raise ValueError("Envie application/json.")
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 65536:
                        raise ValueError("Tamanho de requisição inválido.")
                    raw = json.loads(self.rfile.read(length))
                    if path.endswith("validate"):
                        config, result = runs.checked(raw)
                        return self.send_json(200, {"config": config, **result})
                    return self.send_json(201, runs.start(raw))
                self.send_json(404, {"error": "Recurso não encontrado."})
            except (ValueError, OSError, KeyError, TypeError) as error:
                self.send_json(400, {"error": str(error)})

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch()

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--origin", default="http://127.0.0.1:5173")
    args = parser.parse_args()
    runs = Runs(ROOT / "dashboard" / "training-runs")
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(runs, args.origin)
    )
    print(f"Training API: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runs.close()
        server.server_close()
