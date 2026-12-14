"""Project paths and model cache locations.

All model weights live under ``<project>/models`` so they are downloaded once,
easy to find, easy to delete, and never committed (the folder is git-ignored).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("ECHOLINGO_MODELS_DIR", PROJECT_ROOT / "models"))
MANIFEST_PATH = PROJECT_ROOT / "models.json"


def configure_caches() -> None:
    """Point every library's download cache into MODELS_DIR. Call before importing them."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
    os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
    os.environ.setdefault("TTS_HOME", str(MODELS_DIR / "tts"))
    # Avoid symlinks in the HF cache: they need Developer Mode on Windows.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def go_offline() -> None:
    """Forbid network access from Hugging Face libraries (use after setup)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def load_manifest() -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)["models"]


def model_dir(key: str) -> Path:
    """Local folder for a Hugging Face model from the manifest."""
    return MODELS_DIR / key
