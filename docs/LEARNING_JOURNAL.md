# Learning journal

A step-by-step story of how EchoLingo was built, written so you can learn it from scratch. Each entry covers **what** we did, **why**, the **concepts** behind it, the **commands** used, and any **problems** we hit.

---

## Step 0 — Setting up the repository

### What we did
Created a Git repository, added a README, the project plan, a progress log, this journal and a `.gitignore`, then pushed everything to GitHub.

### Concepts

**Git** keeps a history of every change to your files. Each saved snapshot is a *commit*. A commit records who made it (the *author*), when, and a message saying why.

**Author identity.** Git takes the author from your settings:
```powershell
git config --global user.name    # sampnp
git config --global user.email
```
Every commit in this project uses that identity, so you are the sole author.

**Remote.** A *remote* is a copy of the repository on another machine, here GitHub. `git push` sends your local commits there.

**.gitignore** lists files Git must never track. We ignore three kinds:
1. **Private data:** voice recordings and *speaker embeddings* (numeric fingerprints of a voice). These are personal data and must never go into a public repository.
2. **Model weights:** neural network files that can be gigabytes in size. Some licences also forbid redistributing them.
3. **Generated junk:** virtual environments, caches and `__pycache__`.

### Two logs, two purposes
- `PROGRESS_LOG.md` is the engineering record: commands, measurements, blockers. Its facts must be true.
- `LEARNING_JOURNAL.md` (this file) is the teaching record: why things are the way they are.

### Commands
```powershell
git init
git branch -M main
git remote add origin https://github.com/sampnp/echolingo.git
git add .
git commit -m "Initial project setup: plan, logs and gitignore"
git push -u origin main
```
`-u` links your local `main` branch to `origin/main`, so later a plain `git push` is enough.

---

## Step 1 — Narrowing the scope

### What we did
Removed the web app from the plan. EchoLingo is now a **command-line tool** focused on one thing: making the dubbed English voice as good as possible, with measured evidence.

### Why
For a portfolio project, the impressive part is the AI pipeline and the numbers that prove it works, not a login page or upload form. A web app would have added FastAPI, React, SQLite and a job server: a lot of extra code to learn and maintain, none of which improves the voice.

### Other decisions and the reasons behind them

**Python 3.11, not 3.14.** AI libraries are compiled against specific Python versions and lag behind new releases. Python 3.14 is too new for the voice and audio libraries we need. `uv` is a fast tool that can install and manage a specific Python version for one project without touching your system Python.

**Separate translation step.** Whisper (the speech recognition model) can translate Japanese speech straight to English, but it is weak at that. A pipeline usually works better when each model does one job well:
1. Whisper turns Japanese **speech** into Japanese **text** (transcription).
2. A translation model turns Japanese text into English text.

We keep Whisper's direct translation as a *baseline*, a simple reference point, and use a score called chrF to measure which approach is better instead of guessing.

**Adapter for the voice model.** An *adapter* is a small wrapper with a fixed interface, something like `synthesize(text, reference_audio) -> wav`. Every voice model gets its own adapter, so swapping XTTS-v2 for another model changes one file, not the whole pipeline. This matters because XTTS-v2's licence only allows non-commercial use, so we want to compare it with an MIT-licensed model.

**One process per heavy stage.** Each AI model loads gigabytes into RAM. Running each stage as its own short-lived process means the operating system frees all of that memory when the stage ends, so models never pile up in RAM.
