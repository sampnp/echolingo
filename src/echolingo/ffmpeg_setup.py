"""Locate FFmpeg and make its shared libraries loadable on Windows.

torchcodec (used by coqui-tts for audio I/O) loads FFmpeg's DLLs at import
time. Since Python 3.8, Windows extension modules no longer search PATH for
dependent DLLs, so the FFmpeg ``bin`` folder must be registered with
``os.add_dll_directory`` before ``TTS`` or ``torchcodec`` is imported.

Search order:
1. ``ECHOLINGO_FFMPEG_DIR`` environment variable (a folder containing ffmpeg.exe).
2. The folder of ``ffmpeg`` on PATH, if it contains the shared DLLs.
3. The winget "Gyan.FFmpeg.Shared" install location.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

_EXE = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
_registered = False


def _has_shared_libs(folder: Path) -> bool:
    return any(folder.glob("avcodec-*.dll")) if sys.platform == "win32" else True


def find_ffmpeg_dir() -> Path | None:
    """Return the folder holding ffmpeg/ffprobe (and their DLLs on Windows)."""
    env = os.environ.get("ECHOLINGO_FFMPEG_DIR")
    if env and (Path(env) / _EXE).exists():
        return Path(env)

    on_path = shutil.which("ffmpeg")
    if on_path:
        folder = Path(on_path).resolve().parent
        if _has_shared_libs(folder):
            return folder

    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        pattern = os.path.join(
            local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg.Shared*", "ffmpeg-*", "bin"
        )
        for match in sorted(glob.glob(pattern), reverse=True):
            if (Path(match) / _EXE).exists():
                return Path(match)
    return None


def ffmpeg_exe(name: str = "ffmpeg") -> str:
    """Full path to ``ffmpeg`` or ``ffprobe``; raises if FFmpeg cannot be found."""
    folder = find_ffmpeg_dir()
    if folder is None:
        raise FileNotFoundError(
            "FFmpeg not found. Install it (winget install Gyan.FFmpeg.Shared) "
            "or set ECHOLINGO_FFMPEG_DIR to the folder containing ffmpeg.exe."
        )
    suffix = ".exe" if sys.platform == "win32" else ""
    return str(folder / f"{name}{suffix}")


def register_ffmpeg_dlls() -> Path | None:
    """Make FFmpeg DLLs loadable for torchcodec. Safe to call more than once."""
    global _registered
    folder = find_ffmpeg_dir()
    if folder is None or _registered:
        return folder
    if sys.platform == "win32":
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    _registered = True
    return folder
