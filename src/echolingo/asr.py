"""Japanese speech recognition and Whisper's direct speech-to-English baseline."""

from __future__ import annotations

from pathlib import Path

from .paths import model_dir


def load_whisper(threads: int = 8):
    from faster_whisper import WhisperModel

    return WhisperModel(str(model_dir("whisper-medium")), device="cpu", compute_type="int8", cpu_threads=threads)


def transcribe(model, wav_path: Path, language: str = "ja") -> dict:
    """Transcribe with word timestamps. Returns segments, each with its words."""
    segments, info = model.transcribe(str(wav_path), language=language, task="transcribe", beam_size=5,
                                      word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
    out = []
    for s in segments:
        out.append({
            "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
            "words": [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word,
                       "probability": round(w.probability, 3)} for w in (s.words or [])],
        })
    return {"language": info.language, "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 3), "segments": out}


def whisper_translate(model, wav_path: Path, language: str = "ja") -> list[dict]:
    """Whisper's built-in speech -> English translation (kept as a baseline)."""
    segments, _ = model.transcribe(str(wav_path), language=language, task="translate", beam_size=5,
                                   vad_filter=False, condition_on_previous_text=False)
    return [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()} for s in segments]


def transcribe_english(model, audio, beam_size: int = 5) -> str:
    """Used for the intelligibility check of generated English speech.
    ``audio`` is a file path or a 16 kHz mono float32 NumPy array."""
    src = str(audio) if isinstance(audio, Path) else audio
    segments, _ = model.transcribe(src, language="en", task="transcribe", beam_size=beam_size,
                                   vad_filter=False, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments).strip()
