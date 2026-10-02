from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

from config import arguments, validate_data


def main():
    output = Path(sys.argv[1]).resolve()
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))

    # The parent owns stdin; its disappearance must not leave a GPU job orphaned.
    def watch_parent():
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            # Avoid a blocking CRT read: native numerical imports also take CRT locks.
            peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
            peek.argtypes = [
                wintypes.HANDLE,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            peek.restype = wintypes.BOOL
            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            while peek(handle, None, 0, None, None, None):
                time.sleep(0.5)
        else:
            os.read(sys.stdin.fileno(), 1)
        os._exit(130)

    threading.Thread(target=watch_parent, daemon=True).start()
    print("Validando os dados antes do treinamento...", flush=True)
    validate_data(config)
    from train_torch_residual_mlp_from_base import main as train

    def progress(event):
        if any(
            not math.isfinite(event[key]) for key in ("train_loss", "validation_loss")
        ):
            raise ValueError("Loss não finita; treinamento interrompido.")
        with (output / "progress.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, allow_nan=False) + "\n")
        print(
            f"Época {event['epoch']}: treino={event['train_loss']:.6f} validação={event['validation_loss']:.6f}",
            flush=True,
        )

    sys.argv = ["train_torch_residual_mlp_from_base.py", *arguments(config, output)]
    print("Treinando MLP residual PyTorch...", flush=True)
    train(progress_callback=progress)


if __name__ == "__main__":
    main()
