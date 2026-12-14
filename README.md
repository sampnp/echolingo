# EchoLingo

A local, offline application that turns a short Japanese recording into English speech that sounds like the original (consenting) speaker.

Pipeline: **decode → (optional) music separation → Japanese transcription → English translation → human review → voice-cloned English synthesis → evaluation → mix/export**.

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

# 4. Download pinned models into .\models (about 4 GB, once)
#    XTTS-v2 is non-commercial (https://coqui.ai/cpml): add the flag only if you accept its licence.
uv run python scripts/download_models.py --accept-xtts-license
```

After step 4 everything runs offline. Model details and licences: [docs/MODELS.md](docs/MODELS.md).

## Status

Early development. See [docs/PLAN.md](docs/PLAN.md) for the full plan, [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) for what has been done and measured, and [docs/LEARNING_JOURNAL.md](docs/LEARNING_JOURNAL.md) for a beginner-friendly explanation of every step.
