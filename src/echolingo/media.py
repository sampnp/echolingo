"""Media validation, audio extraction and video muxing with FFmpeg."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .ffmpeg_setup import ffmpeg_exe

MAX_INPUT_SECONDS = 60.0
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
SUPPORTED_SUFFIXES = {".wav", ".mp3", ".mp4", ".m4a"}


class MediaError(ValueError):
    """The input file cannot be used (unsupported, empty, too long, no audio...)."""


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise MediaError(f"{Path(cmd[0]).name} failed: {proc.stderr.strip()[-500:]}")
    return proc


def probe(path: Path) -> dict:
    """Stream and container metadata from ffprobe."""
    out = _run([ffmpeg_exe("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    return json.loads(out.stdout)


def validate(path: Path) -> dict:
    """Check size, type, audio presence and duration. Returns a summary dict."""
    if not path.is_file():
        raise MediaError(f"File not found: {path}")
    size = path.stat().st_size
    if size == 0:
        raise MediaError("File is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise MediaError(f"File is {size / 2**20:.1f} MiB; the limit is {MAX_UPLOAD_BYTES // 2**20} MiB.")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise MediaError(f"Unsupported file type {path.suffix}; use one of {sorted(SUPPORTED_SUFFIXES)}.")

    info = probe(path)
    streams = info.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1]
    if not audio:
        raise MediaError("No audio stream found." + (" The video has no sound track." if video else ""))
    duration = float(info.get("format", {}).get("duration") or audio[0].get("duration") or 0)
    if duration <= 0:
        raise MediaError("Could not determine a positive duration.")

    a = audio[0]
    return {
        "size_bytes": size,
        "container_seconds": round(duration, 3),
        "has_video": bool(video),
        "audio_codec": a.get("codec_name"),
        "sample_rate": int(a.get("sample_rate", 0)),
        "channels": int(a.get("channels", 0)),
        "video": {"codec": video[0].get("codec_name"), "width": video[0].get("width"),
                  "height": video[0].get("height")} if video else None,
        "over_duration_cap": duration > MAX_INPUT_SECONDS,
    }


def extract_audio(src: Path, dst: Path, sample_rate: int | None = None, channels: int | None = None,
                  max_seconds: float = MAX_INPUT_SECONDS) -> Path:
    """Decode the first audio stream to lossless WAV (float32), capped at ``max_seconds``."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-map", "0:a:0", "-vn", "-t", f"{max_seconds:.3f}"]
    if sample_rate:
        cmd += ["-ar", str(sample_rate)]
    if channels:
        cmd += ["-ac", str(channels)]
    cmd += ["-c:a", "pcm_f32le", str(dst)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(cmd)
    return dst


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def check_decoded(path: Path) -> dict:
    """Measure what was actually decoded: duration, peak and silence."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    seconds = len(audio) / sr if sr else 0.0
    if seconds <= 0:
        raise MediaError("Decoded audio is empty.")
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio**2)))
    if peak < 1e-4:
        raise MediaError("Decoded audio is silent.")
    return {"decoded_seconds": round(seconds, 3), "peak": round(peak, 4), "rms": round(rms, 5),
            "clipped_fraction": round(float(np.mean(np.abs(audio) >= 0.999)), 6)}


def mux_video(video_src: Path, audio_wav: Path, dst: Path, metadata_comment: str) -> dict:
    """Replace the video's audio. If the new audio is longer, freeze the last frame;
    if shorter, pad the audio with silence. Speech speed is never changed."""
    v_seconds = float(probe(video_src)["format"]["duration"])
    a_seconds = sf.info(str(audio_wav)).duration
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_src), "-i", str(audio_wav),
           "-map", "0:v:0", "-map", "1:a:0"]
    if a_seconds > v_seconds + 0.01:
        cmd += ["-vf", f"tpad=stop_mode=clone:stop_duration={a_seconds - v_seconds:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        mode = "froze last frame"
    else:
        cmd += ["-af", f"apad=whole_dur={v_seconds:.3f}", "-c:v", "copy"]
        mode = "padded audio with silence"
    # Both branches already make audio and video the same length.
    cmd += ["-c:a", "aac", "-b:a", "192k",
            "-metadata", f"comment={metadata_comment}",
            "-metadata:s:a:0", "title=English (AI-generated voice)", "-metadata:s:a:0", "language=eng",
            str(dst)]
    _run(cmd)
    return {"video_seconds": round(v_seconds, 3), "english_audio_seconds": round(a_seconds, 3), "mode": mode}
