"""Report the machine and software environment (plan step V01).

Usage: uv run python scripts/check_env.py [--json out.json]
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echolingo.ffmpeg_setup import ffmpeg_exe, find_ffmpeg_dir  # noqa: E402
from echolingo.paths import MODELS_DIR, PROJECT_ROOT  # noqa: E402

PACKAGES = ["torch", "torchaudio", "torchcodec", "faster-whisper", "ctranslate2", "demucs", "silero-vad",
            "coqui-tts", "transformers", "sentencepiece", "speechbrain", "soundfile", "numpy", "psutil",
            "jiwer", "sacrebleu"]


def first_line(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    import psutil
    import torch

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(PROJECT_ROOT)
    ffdir = find_ffmpeg_dir()
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
        "ram_total_gib": round(vm.total / 2**30, 1),
        "ram_available_gib": round(vm.available / 2**30, 1),
        "disk_free_gib": round(disk.free / 2**30, 1),
        "python": sys.version.split()[0],
        "ffmpeg_dir": str(ffdir) if ffdir else None,
        "ffmpeg": first_line([ffmpeg_exe("ffmpeg"), "-version"]) if ffdir else "not found",
        "ffprobe": first_line([ffmpeg_exe("ffprobe"), "-version"]) if ffdir else "not found",
        "torch_default_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "cuda_available": torch.cuda.is_available(),
        "models_dir": str(MODELS_DIR),
        "packages": {p: md.version(p) for p in PACKAGES},
    }
    text = json.dumps(info, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
