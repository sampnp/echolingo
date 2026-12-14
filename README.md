# EchoLingo

A local, offline application that turns a short Japanese recording into English speech that sounds like the original (consenting) speaker.

Pipeline: **decode → (optional) music separation → Japanese transcription → English translation → human review → voice-cloned English synthesis → evaluation → mix/export**.

- Runs on CPU only (Windows laptop, Ryzen 7 8840HS, 32 GB RAM). No paid APIs or cloud services.
- Every voice used must belong to a speaker who has given permission.
- All generated English audio is labelled as AI-generated.

## Status

Early development. See [docs/PLAN.md](docs/PLAN.md) for the full plan, [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) for what has been done and measured, and [docs/LEARNING_JOURNAL.md](docs/LEARNING_JOURNAL.md) for a beginner-friendly explanation of every step.
