"""XTTS-v2 adapter: zero-shot voice cloning (no weights are updated).

The speaker's voice is captured once per speaker as *conditioning latents*
computed from reference audio, then reused for every sentence.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .ffmpeg_setup import register_ffmpeg_dlls
from .paths import model_dir

OUTPUT_SR = 24000
MAX_CHARS = 220  # XTTS-v2 warns above ~250 characters for English


def split_sentences(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split at sentence boundaries; break overlong sentences at commas, then spaces."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    for s in sentences:
        while len(s) > max_chars:
            cut = s.rfind(", ", 0, max_chars)
            cut = cut + 1 if cut > 0 else s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
    return out


class XttsVoice:
    name = "xtts-v2"

    def __init__(self, threads: int = 8) -> None:
        register_ffmpeg_dlls()
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        torch.set_num_threads(threads)
        d = str(model_dir("xtts-v2"))
        self.config = XttsConfig()
        self.config.load_json(os.path.join(d, "config.json"))
        self.model = Xtts.init_from_config(self.config)
        self.model.load_checkpoint(self.config, checkpoint_dir=d, use_deepspeed=False)
        self.model.eval()

    def condition(self, reference_wavs: list[Path]) -> tuple:
        import torch

        c = self.config
        with torch.inference_mode():
            return self.model.get_conditioning_latents(
                audio_path=[str(p) for p in reference_wavs], max_ref_length=c.max_ref_len,
                gpt_cond_len=c.gpt_cond_len, gpt_cond_chunk_len=c.gpt_cond_chunk_len,
                sound_norm_refs=c.sound_norm_refs,
            )

    def synthesize(self, text: str, conditioning: tuple, language: str = "en", seed: int = 0,
                   temperature: float | None = None) -> np.ndarray:
        import torch

        gpt_cond_latent, speaker_embedding = conditioning
        c = self.config
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.inference(
                text, language, gpt_cond_latent, speaker_embedding,
                temperature=temperature if temperature is not None else c.temperature,
                length_penalty=c.length_penalty, repetition_penalty=c.repetition_penalty,
                top_k=c.top_k, top_p=c.top_p, enable_text_splitting=False,
            )
        return np.asarray(out["wav"], dtype=np.float32)


def check_speech(wav: np.ndarray, text: str, sr: int = OUTPUT_SR) -> list[str]:
    """Cheap automatic checks for blank, clipped, truncated or runaway output."""
    warnings = []
    seconds = len(wav) / sr
    if seconds == 0 or float(np.sqrt(np.mean(wav**2))) < 0.003:
        warnings.append("blank or near-silent output")
        return warnings
    if float(np.abs(wav).max()) >= 0.999:
        warnings.append("clipped peaks")
    words = max(1, len(text.split()))
    expected = words / 2.6  # ~2.6 English words per second of natural speech
    if seconds > 2.2 * expected + 1.0:
        warnings.append(f"much longer than expected ({seconds:.1f}s for {words} words): possible repetition")
    if seconds < 0.3 * expected:
        warnings.append(f"much shorter than expected ({seconds:.1f}s for {words} words): possible truncation")
    return warnings
