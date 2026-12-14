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

---

## Step 2 (V01) — Building the environment

### What we did
Installed FFmpeg and Python 3.11, installed every AI library at exact versions, downloaded the AI models at exact versions, and proved they all load **without internet**.

### Concepts

**Virtual environment (`.venv`).** A private folder holding one Python interpreter plus the packages for this project only. Two projects needing different versions of the same library never clash. `uv sync` builds it; `uv run python ...` runs Python inside it.

**`pyproject.toml` and `uv.lock`.**
- `pyproject.toml` says *what* we need ("faster-whisper", "torch"...).
- `uv.lock` records *exactly which versions* were chosen (138 packages), so anyone running `uv sync` later gets the identical set. This is called **pinning**, and it is why "it works on my machine" stays true next month.

**CPU builds of PyTorch.** PyTorch normally ships with NVIDIA GPU code (gigabytes of it). We have no NVIDIA GPU, so `pyproject.toml` points `torch` at PyTorch's CPU-only package index, which is much smaller.

**FFmpeg.** The Swiss-army knife of audio and video: it decodes MP3/MP4/WAV, converts sample rates, and muxes audio back into video. It comes in two forms:
- *static*: one big `ffmpeg.exe` with everything baked in;
- *shared*: a small `ffmpeg.exe` plus separate `.dll` libraries (`avcodec`, `avformat`...).

Python libraries such as `torchcodec` don't run `ffmpeg.exe`; they load the DLLs directly. So we need the **shared** build.

**DLL search on Windows.** A DLL is a Windows code library loaded at runtime. Since Python 3.8, Python no longer looks in `PATH` for the DLLs that compiled extensions depend on, for security reasons. You must register the folder with `os.add_dll_directory(folder)`. That is all `src/echolingo/ffmpeg_setup.py` does.

**Model weights and revisions.** A model is code (in a library) plus *weights*, the billions of learned numbers stored in files like `model.bin`. On Hugging Face, every version of a model repository has a commit hash (*revision*). We record each hash in `models.json` and download that exact revision, just like `uv.lock` does for code.

**What each model does**

| Model | Job |
|---|---|
| Whisper medium | Listens to Japanese speech and writes Japanese text |
| opus-mt-ja-en | Translates Japanese text to English text |
| XTTS-v2 | Speaks English text in a voice copied from a short sample (*zero-shot voice cloning*: no training on the speaker) |
| ECAPA-TDNN | Turns a voice into 192 numbers (a *speaker embedding*); similar voices give similar numbers, which lets us score resemblance |
| HTDemucs | Splits a recording into vocals and background music |
| Silero VAD | Finds where in the audio someone is actually speaking (*voice activity detection*) |

**INT8.** Model numbers are normally 32-bit floats. *Quantising* them to 8-bit integers makes the model about 4× smaller and much faster on CPU, with a small accuracy cost. That is what `compute_type="int8"` does for Whisper.

**Threads.** The CPU has 8 cores / 16 threads. PyTorch uses 8 threads by default, but we saw that importing other libraries reduced it to 1, which would make everything about 8× slower. Lesson: **measure, don't assume**. Our pipeline sets the thread count explicitly.

**Licences.** Open models still come with conditions. MIT and Apache-2.0 allow almost anything. XTTS-v2's CPML allows **non-commercial use only**. The plan forbids accepting a licence on the user's behalf, so the download script refuses XTTS-v2 unless you pass `--accept-xtts-license` yourself.

### Problems we hit and how we debugged them
1. **`ImportError: torchcodec is required`.** Read the error message: it told us the exact fix (`coqui-tts[codec]`). *Extras* in square brackets install optional dependencies.
2. **`Could not load libtorchcodec_core4.dll`.** Listing the files in the torchcodec folder (`core4`...`core9`) showed it supports FFmpeg 4–9, so the version wasn't the problem; the missing DLLs were. Switched to the shared FFmpeg build.
3. **`No module named 'six'`.** A bug in coqui-tts: it uses a package without declaring it. Fixed by declaring it ourselves.
4. **Demucs model "0 MB".** Our size check looked in the wrong folder. Reading demucs' source code (`pretrained.py`) showed version 4.1 downloads from Hugging Face instead of the old location.
5. **SpeechBrain went online in offline mode.** Its `hyperparams.yaml` hard-codes the online name. Fixed by overriding `pretrained_path` with the local folder.

6. **XTTS crashed while speaking (`'NoneType' object has no attribute 'get_seq_length'`).** coqui-tts said it needs `transformers>=4.57` with *no upper limit*, so uv installed the newest (5.27), which changed internals coqui-tts relies on. Fix: an upper bound, `transformers>=4.57,<5`. Lesson: a dependency range without an upper bound is a promise the library author can't actually keep. When something breaks after an install, check the versions first.

**General debugging recipe:** read the full error, find the first line that mentions *your* code or the library entry point, then read the library's own source if the message isn't enough.

### First synthesis, and what RTF means
We made XTTS speak one English sentence using a built-in demo voice (not a clone yet: we are still waiting for a consenting Japanese speaker's clip). It produced 5.4 s of audio in 12.8 s.

**Real-time factor (RTF)** = time spent generating ÷ length of audio generated = 12.8 / 5.4 ≈ **2.4**. Below 1 means faster than real time. On a laptop CPU with no GPU, 2.4 is good: a 15-second English line takes about 35 seconds.

We also checked the audio *automatically*: Whisper transcribed it and got the sentence back word for word. Using one model to check another is a cheap proxy for "a human could understand this". It is the core idea behind the WER metric in step V13.

### Commands
```powershell
winget install --id Gyan.FFmpeg.Shared -e
uv python install 3.11
uv sync
uv run python scripts/check_env.py
uv run python scripts/download_models.py --accept-xtts-license
```
