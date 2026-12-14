"""Generate synthetic multilingual test clips with XTTS-v2 built-in demo voices.

The voices are XTTS's bundled studio speakers, not recordings of real people,
so no consent issue arises. Output: fixtures/synthetic/<id>.wav (git-ignored).

Usage: uv run python scripts/make_synthetic_fixtures.py [--only syn-es syn-fr]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echolingo.paths import configure_caches, go_offline  # noqa: E402

configure_caches()
go_offline()

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import re  # noqa: E402
import unicodedata  # noqa: E402

import jiwer  # noqa: E402

from echolingo.asr import load_whisper  # noqa: E402
from echolingo.tts_xtts import OUTPUT_SR, XttsVoice, split_sentences  # noqa: E402


def _norm(text: str) -> str:
    """Lowercase and drop punctuation/symbols. (Regex \\w would also drop combining
    vowel signs in scripts such as Devanagari, corrupting the comparison.)"""
    kept = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text.lower())
    return re.sub(r"\s+", " ", kept).strip()


def _sentences(text: str, lang: str, min_chars: int = 25) -> list[str]:
    """Split into sentences, merging very short ones into the previous sentence
    (XTTS tends to babble on very short inputs)."""
    if lang == "hi":
        raw = [x.strip() for x in text.replace("।", "।\n").split("\n") if x.strip()]
    elif lang == "ar":
        raw = [text.strip()]
    else:
        raw = split_sentences(text)
    out: list[str] = []
    for sentence in raw:
        if out and len(sentence) < min_chars:
            out[-1] = f"{out[-1]} {sentence}"
        else:
            out.append(sentence)
    return out


def _resample16(wav):
    import torch
    import torchaudio.functional as F

    return F.resample(torch.from_numpy(wav), OUTPUT_SR, 16000).numpy()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    p.add_argument("--attempts", type=int, default=4, help="takes per sentence; the best by CER is kept")
    args = p.parse_args()
    folder = ROOT / "fixtures" / "synthetic"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    tts = XttsVoice()
    whisper = load_whisper()
    report = {}
    speakers = tts.model.speaker_manager.speakers
    pause = np.zeros(int(0.35 * OUTPUT_SR), dtype=np.float32)
    for cid, clip in manifest["clips"].items():
        if args.only and cid not in args.only:
            continue
        lat = speakers[clip["speaker"]]
        cond = (lat["gpt_cond_latent"], lat["speaker_embedding"])
        parts = []
        for k, sentence in enumerate(_sentences(clip["text"], clip["xtts_lang"])):
            best = None
            for attempt in range(args.attempts):
                wav = tts.synthesize(sentence.strip(), cond, language=clip["xtts_lang"], seed=k * 100 + attempt)
                segs, _ = whisper.transcribe(_resample16(wav), language=clip["xtts_lang"], beam_size=5,
                                             condition_on_previous_text=False)
                heard = " ".join(x.text.strip() for x in segs)
                cer = jiwer.cer(_norm(sentence), _norm(heard) or "-")
                if best is None or cer < best[0]:
                    best = (cer, wav, attempt)
                if cer <= 0.05:
                    break
            report.setdefault(cid, []).append({"sentence": k, "cer": round(best[0], 3), "take": best[2]})
            parts += [best[1], pause]
        wav = np.concatenate([pause] + parts)
        wav *= 0.9 / max(1e-9, float(np.abs(wav).max()))
        sf.write(str(folder / f"{cid}.wav"), wav, OUTPUT_SR)
        print(f"{cid}: {len(wav) / OUTPUT_SR:.1f}s ({clip['speaker']}, {clip['xtts_lang']}) "
              f"sentence CERs {[r['cer'] for r in report[cid]]}", flush=True)
    report_path = folder / "generation_report.json"
    old = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report_path.write_text(json.dumps({**old, **report}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
