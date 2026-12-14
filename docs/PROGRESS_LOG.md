# Progress log

Factual record required by the plan: commands run, observed outcomes, measurements and blockers. Numbers here are only ever real measurements.

## 2026-12-15 — Step 0: Repository setup

**Done**
- Initialised the Git repository and connected it to `github.com/sampnp/echolingo`.
- Added the plan (`docs/PLAN.md`), this log, the learning journal and a `.gitignore` that keeps audio, embeddings, model weights and job data out of Git.

**Environment observed (pre-V01)**
- Python on PATH: 3.14.3. Also installed: CPython 3.12.13 (via uv). `uv` is available.
- FFmpeg / ffprobe: **not installed** (blocker for V01).
- Logical CPUs: 16. Free disk on C: 171 GB.

**Open blockers**
- FFmpeg needs installing.
- No consenting Japanese speech fixture yet (V02).

## 2026-12-15 — Step 1: Scope revision

- Removed the web application (original V18–V20) from `docs/PLAN.md`; replaced with a command-line tool, a resumable job folder and output/privacy requirements.
- Updated the candidate stack: Whisper medium/large-v3 for transcription, a dedicated local Japanese→English text translation model with Whisper `translate` as baseline, and an MIT-licensed voice model as a comparison for XTTS-v2.
