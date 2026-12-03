"""Run MLX-LM LoRA fine-tuning on Apple Silicon Metal GPU."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    env = os.environ.copy()
    env.setdefault("SSL_CERT_FILE", certifi.where())
    config_path = ROOT / "training" / "lora_config.yaml"

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "-c",
        str(config_path),
    ]
    print("[LocalMind-SLM] Starting Apple Silicon LoRA Fine-Tuning...")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    print("\n[LocalMind-SLM] LoRA training complete -> adapters/localmind_lora/")


if __name__ == "__main__":
    main()
