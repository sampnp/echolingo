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

---

## Step 3 (V03) — The first working prototype

### What we built
One command takes a Japanese video and produces English speech in the original speakers' voices:

```powershell
uv run python -m echolingo.prototype fixtures/private/clip01.mp4 --speakers 2
```

The pipeline, one module per job:

```
clip01.mp4
  │  media.py        validate with ffprobe, decode to lossless WAV with ffmpeg
  ▼
original.wav ──► mono16k.wav
  │  speakers.py     Silero VAD: where is speech?   ECAPA: whose voice is it?
  ▼                  pick clean reference clips per speaker, hold one clip back
  │  asr.py          Whisper: Japanese speech → Japanese text (+ word timestamps)
  ▼
Japanese lines (who said what, when)
  │  mt.py           opus-mt: Japanese text → English text
  ▼
English lines
  │  tts_xtts.py     XTTS-v2: English text + speaker's reference audio → English speech
  │                  Whisper listens to every take; bad takes are regenerated
  ▼
line WAVs ──► placed near their original start times ──► english_voice_AI-generated.wav
  │  media.py        ffmpeg puts the new audio under the original video
  ▼
dubbed_english_AI-generated.mp4  +  report.json / report.md
```

`prototype.py` runs these stages in order, inside a `Profiler`, which records time and memory for each one.

### Concepts

**Sample rate.** Digital audio is a list of loudness measurements, *samples*. 16,000 samples per second (16 kHz) is enough for speech recognition; XTTS outputs 24 kHz; music is usually 44.1 kHz. Each model expects a particular rate, so we keep one lossless original and make a model-specific copy for each stage. *Lossless* (WAV, float32) means no quality is lost when it's re-saved, unlike MP3.

**Voice activity detection (VAD).** Silero VAD is a tiny model that marks each moment as "speech" or "not speech". It found 16 speech regions in the clip. VAD does **not** remove music; separating sources is Demucs' job.

**Speaker embeddings and cosine similarity.** ECAPA-TDNN turns a voice clip into 192 numbers, a point in "voice space". Clips of the same person land close together. *Cosine similarity* measures how close: 1.0 means the same direction, 0 means unrelated. In our clip, the barista's lines scored about 0.58 with each other and only 0.11 against the customer's lines. That's how we discovered there were two speakers.

**Clustering (k-means).** To split regions into *k* voices automatically: start with *k* centre points, assign every region to its nearest centre, move each centre to the average of its members, and repeat until nothing changes. Short regions (under 1 s) give unreliable embeddings, so the centres are computed from longer ones, and short regions simply join the nearest centre. This is a simple form of *speaker diarization* ("who spoke when").

**Word timestamps.** Whisper can report when each word starts and ends. We use these to cut its sentences into lines wherever the speaker changes, so each line can be spoken in the right voice.

**Zero-shot voice cloning (XTTS-v2).** No training happens. XTTS listens to the reference audio once and compresses it into *conditioning latents*: a numeric summary of how the voice sounds. Every English sentence is then generated "in the style of" those latents. The model never changes; only its input does.

**Held-out reference.** For each speaker we hold back one clip that XTTS never hears. Comparing the generated English with that unseen clip is a fairer resemblance test than comparing with the audio XTTS copied from. It's the same reason exams don't reuse homework questions.

**Sampling, seeds and retries.** XTTS generates speech token by token, picking each one with some randomness (controlled by *temperature*). That's why it sounds natural, but occasionally it rambles or garbles a sentence. A *seed* fixes the random choices, so the same seed gives the same audio (runs 2 and 3 matched exactly). If a take is bad, a different seed gives a different take. Our verifier lets Whisper listen to each take and computes the *word error rate*: (substitutions + deletions + insertions) ÷ reference words. If WER > 0.2, or the duration is implausible, we retry up to 3 times. This turned an overall WER of 0.075 into 0.000.

**Real-time factor (RTF).** Generation seconds ÷ audio seconds. We separate pure XTTS time (RTF about 3.4–4.1 here) from time spent loading models and verifying, so each number means one thing.

**Never change speech speed to fit.** Each English line is placed at its original start time, or just after the previous line if they would overlap. If the English runs longer than the video, the last video frame is frozen; if it's shorter, the audio is padded with silence. That's why the output is labelled a *dub*, not lip-synced.

**Proving "offline".** Setting `HF_HUB_OFFLINE=1` asks libraries to stay offline. `scripts/run_offline.py` goes further: it replaces Python's `socket.connect` so *any* internet connection raises an error. The run finished with 0 blocked attempts. That's evidence, not a promise.

### What the measurements told us
- Speech recognition and voice cloning work well: Whisper understood 100% of the English it heard back.
- Voice resemblance is real but partial: generated-vs-real similarity is 0.47–0.50, against 0.17 for a different person and 0.52–0.74 for the real person.
- **Translation is the weak link.** opus-mt turned アイスコーヒー into "ice cream coffee". Whisper's direct translation did better in places but merged lines. That's the next thing to improve.

### Ethics note
The clip is a public video of people who did not consent to voice cloning. You chose to use it for a private experiment, so its outputs stay on your laptop. For anything you publish, use a voice whose owner has agreed, such as your own.

### Problems we hit
1. **`UnicodeEncodeError` printing Japanese.** The Windows console uses the old cp1252 encoding. Fix: `sys.stdout.reconfigure(encoding="utf-8")`.
2. **A garbled line ("Can I bidet?").** Found by having the computer *listen* to its own output. Fixed with verification and retries.
3. **`_free()` didn't free memory.** `del x` inside a helper function only deletes the helper's own name for the object. The model stays alive while the caller still holds a reference. Fix: `del model` where it was created, then `gc.collect()`.
4. **A wrong similarity reference.** The first version took the audio *span* from the first to the last reference clip, which in a dialogue includes the other speaker. Fix: embed exactly the audio XTTS was conditioned on.

---

## Step 4 — From Japanese-only to any language

### What we did
Made the pipeline language-independent, added a local large language model (LLM) as the translator, built multilingual test clips and measured three translators across six languages.

### Concepts

**Language identification.** Whisper's first decoding step predicts which language is being spoken, with a probability. It picked the right language in all 7 test clips (probabilities 0.89–1.00). Never hard-code what a model can detect, but allow an override (`--source-lang`) for when it's wrong.

**Running an LLM on a CPU: GGUF and quantisation.** Qwen2.5-7B has about 7 billion parameters. At 16 bits each that's about 15 GB, too slow on a laptop CPU. **GGUF** is llama.cpp's file format for *quantised* models: Q4_K_M stores most weights in about 4 bits, so it's 4.7 GB and fast enough on CPU, at a small quality cost. `llama-cpp-python` is the Python wrapper around the llama.cpp engine.

**Why an LLM translates better.** opus-mt translates each sentence alone. An instruction-tuned LLM gets the *whole conversation* plus rules ("keep names, numbers and negations", "don't merge lines"), so it can use context. ご一緒に became "with that" instead of "with me".

**Structured output with a JSON schema.** LLMs sometimes skip items or add chatter. We ask for `{"translations": [{"id": 0, "en": "..."}, ...]}` and pass a JSON schema to llama.cpp, which *constrains the generation*: tokens that would break the schema can't be chosen. Exactly one entry per line comes back, in a machine-readable form. Temperature 0 makes it deterministic.

**chrF: scoring a translation automatically.** chrF compares character n-grams (short chunks of letters) between the machine translation and a trusted reference translation, giving 0–100. It's forgiving of small word-form differences ("reserve" vs "reserved"), which suits translation. It needs a correct reference, so for synthetic clips we wrote the English first and translated *from* it. A **key-facts check** adds a targeted test: did the name, numbers, time and negation survive? Those are the errors that actually mislead a listener.

**Cascaded pipelines and error propagation.** Our pipeline is a *cascade*: speech → text → translation → speech. Each stage only sees the previous stage's output. When Whisper misheard Hindi "seven-thirty", the translator faithfully translated the wrong words and even invented a plausible story ("a smoking section"). Measuring each stage separately (transcript CER, translation chrF, voice WER) shows *where* quality is lost.

**Ablation.** To know whether an idea helps, change one thing at a time and measure:
- v1 → v3 (fragments → whole sentences) fixed dropped content.
- v3 → v2 (adding Whisper's draft) helped Hindi a lot but hurt German and Russian.

So the draft became optional, not the default. Good ideas don't help everywhere; only measurement tells you where.

**Small samples.** Each language had one paragraph. A 2–3 point chrF difference could flip with a different paragraph. Report numbers with their sample size and don't over-claim.

### Problems we hit
1. **Lines split mid-sentence.** Whisper's segments follow pauses, not grammar. Qwen translated only half of a split line. Fix: join same-speaker fragments until a sentence-final punctuation mark.
2. **Garbled Hindi test audio.** XTTS babbles on very short sentences. Fix: best-of-4 takes chosen by character error rate, and very short sentences merged.
3. **`\w` and Indian scripts.** In Python's regex, `\w` doesn't match combining vowel signs (Unicode category "Mn"), so cleaning Hindi text with it deleted parts of words. Fix: remove characters by Unicode category (`P*` punctuation, `S*` symbols).
4. **Overconfident ASR.** We hoped Whisper's word confidence would tell us when to trust the transcript, but its wrong Hindi words still scored about 0.85–0.89. A model's confidence isn't the same as being correct.
5. **A false "second speaker" warning.** One synthetic voice split into two groups that still had 0.64 similarity. Real different people scored 0.11–0.17, so the rule now also requires a low between-group similarity.
