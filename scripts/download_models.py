"""Download the pinned models listed in models.json into ./models.

Usage (PowerShell, from the project root):
    uv run python scripts/download_models.py                 # all models except XTTS-v2
    uv run python scripts/download_models.py --accept-xtts-license
        # also XTTS-v2, ONLY after you have read and accepted the
        # Coqui Public Model License (non-commercial): https://coqui.ai/cpml

Run once with internet; afterwards everything works offline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echolingo.paths import MODELS_DIR, configure_caches, load_manifest, model_dir  # noqa: E402

configure_caches()


def folder_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def download_hf(key: str, spec: dict) -> Path:
    from huggingface_hub import snapshot_download

    target = model_dir(key)
    snapshot_download(
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        allow_patterns=spec.get("allow_patterns"),
        local_dir=target,
    )
    return target


def download_demucs(spec: dict) -> Path:
    from demucs.pretrained import get_model

    # demucs>=4.1 fetches weights from the Hugging Face hub into $HF_HOME.
    get_model(spec["name"])
    cache = MODELS_DIR / "hf" / "hub" / ("models--" + spec["hf_repo_id"].replace("/", "--"))
    got = (cache / "refs" / "main").read_text().strip()
    if got != spec["revision"]:
        print(f"  WARNING: {spec['hf_repo_id']} is at {got}, manifest pins {spec['revision']}")
    return cache


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--accept-xtts-license",
        action="store_true",
        help="Confirm YOU have read and accept the Coqui Public Model License for XTTS-v2.",
    )
    parser.add_argument("--only", nargs="*", help="Download only these manifest keys.")
    args = parser.parse_args()

    manifest = load_manifest()
    report_path = MODELS_DIR / "download_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for key, spec in manifest.items():
        if args.only and key not in args.only:
            continue
        if spec["source"] == "bundled":
            report[key] = {"status": "bundled with pip package"}
            continue
        if spec.get("requires_acceptance") and not args.accept_xtts_license:
            print(f"SKIP {key}: requires licence acceptance ({spec['license']}). "
                  f"Read {spec.get('license_url')} and rerun with --accept-xtts-license.")
            report[key] = {"status": "skipped: licence not accepted"}
            continue

        print(f"Downloading {key} ...", flush=True)
        t0 = time.perf_counter()
        target = download_hf(key, spec) if spec["source"] == "huggingface" else download_demucs(spec)
        secs = time.perf_counter() - t0
        size = folder_mb(target)
        print(f"  done in {secs:.1f}s, {size:.1f} MB on disk at {target}")
        report[key] = {"status": "downloaded", "seconds": round(secs, 1), "mb_on_disk": round(size, 1),
                       "path": str(target)}

        if spec.get("requires_acceptance"):
            accepted = MODELS_DIR / "ACCEPTED_LICENSES.json"
            data = json.loads(accepted.read_text()) if accepted.exists() else {}
            data[key] = {"license": spec["license"], "accepted_by_user_at": datetime.now(timezone.utc).isoformat()}
            accepted.write_text(json.dumps(data, indent=2))

    report_path.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
