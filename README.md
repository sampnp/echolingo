# EchoLingo

A local, offline command-line tool that dubs a short recording in **any major language into English, in the original speaker's own voice**.

Pipeline: **decode → (optional) music separation → speaker detection → transcription with automatic language detection → context-aware English translation (local LLM) → optional human review → zero-shot voice-cloned English synthesis with automatic quality checks → evaluation → mix/export**.

- Runs on CPU only (Windows laptop, Ryzen 7 8840HS, 32 GB RAM). No paid APIs or cloud services.
- Every voice used must belong to a speaker who has given permission.
- All generated English audio is labelled as AI-generated.

## Setup (Windows, PowerShell)

```powershell
# 1. FFmpeg with shared libraries (needed by torchcodec / coqui-tts)
winget install --id Gyan.FFmpeg.Shared -e

# 2. Python 3.11 environment and pinned dependencies (uv: https://docs.astral.sh/uv/)
uv sync

# 3. Check the environment
uv run python scripts/check_env.py

# 4. Download pinned models into .\models (about 9 GB, once)
#    XTTS-v2 is non-commercial (https://coqui.ai/cpml): add the flag only if you accept its licence.
uv run python scripts/download_models.py --accept-xtts-license
```

After step 4 everything runs offline.

## Usage

```powershell
# Audio or video in any supported language (max 60 s) -> English speech in the same voice
uv run python -m echolingo.prototype path\to\clip.mp4

# Force the source language and compare all translators side by side
uv run python -m echolingo.prototype path\to\clip.wav --source-lang es --compare-translators

# Dialogue with two speakers, pause to edit the English before synthesis
uv run python -m echolingo.prototype path\to\clip.mp4 --speakers 2 --review

# Background music: separate vocals first, remix the music under the English voice
uv run python -m echolingo.prototype path\to\clip.mp4 --music

# Same as above with every network connection blocked (proves offline operation)
uv run python scripts/run_offline.py path\to\clip.mp4
```

Each run writes a job folder under `jobs\` containing the Japanese transcript, English translation, reference clips, `english_voice_AI-generated.wav`, the dubbed MP4 (for video input) and `report.md` / `report.json` with stage timings, peak memory and quality checks. Model details and licences: [docs/MODELS.md](docs/MODELS.md).

Measured results across languages: [docs/RESULTS.md](docs/RESULTS.md).

## Status

Early development. See [docs/PLAN.md](docs/PLAN.md) for the full plan, [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) for what has been done and measured, and [docs/LEARNING_JOURNAL.md](docs/LEARNING_JOURNAL.md) for a beginner-friendly explanation of every step.
