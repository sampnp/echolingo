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

## 2026-12-15 — V01: Local environment (complete)

**Commands**
```powershell
winget install --id Gyan.FFmpeg.Shared -e     # replaced the static Gyan.FFmpeg build, see blockers below
uv python install 3.11; uv venv --python 3.11 .venv
uv lock; uv sync                              # 138 packages resolved and pinned in uv.lock
uv run python scripts/check_env.py
uv run python scripts/download_models.py      # all models except XTTS-v2
```

**Observed environment**
- Windows 10.0.26300, AMD64 Family 25 Model 117 (Ryzen 7 8840HS), 8 physical cores / 16 logical CPUs.
- RAM 31.3 GiB total, 11.9 GiB available at check time. Free disk 173.5 GiB.
- Python 3.11.15 (uv). FFmpeg / ffprobe 9.1 (gyan.dev full_build-shared). CUDA not available (CPU only, as designed).
- Torch threads: 8 intra-op / 8 inter-op when imported alone; no `OMP_NUM_THREADS` / `MKL_NUM_THREADS` set. **Observed:** after importing the full library set in one process, `torch.get_num_threads()` returned 1, so pipeline code must call `torch.set_num_threads(8)` explicitly.
- Key packages: torch 2.15.0+cpu, torchaudio 2.11.1+cpu, torchcodec 1.0.0, faster-whisper 1.2.1, ctranslate2 4.9.3, demucs 4.1.0, silero-vad 6.3, coqui-tts 0.28.0, transformers 4.57.6 (pinned below 5, see fix 6), speechbrain 1.1.2.

**Model downloads (measured)**

| Model | Seconds | MB on disk |
|---|---|---|
| whisper-medium | 283.5 | 1530.6 |
| opus-mt-ja-en | 67.3 | 306.4 |
| ecapa-voxceleb | 19.2 | 89.0 |
| htdemucs | 21.3 | 168.1 (duplicated HF cache files, no symlinks) |
| xtts-v2 | 503.3 | 2086.6 (downloaded after the user accepted the CPML on 2026-12-15) |

**Offline load test** (`HF_HUB_OFFLINE=1`, one process, 8 torch threads)

| Model | Load seconds | Process RSS after load (MiB) | Result |
|---|---|---|---|
| faster-whisper medium INT8 | 2.6 | 217 | loaded |
| opus-mt-ja-en (load + 1 sentence) | 4.8 | 595 | 今日はとても良い天気ですね。 → "The weather is very nice today, isn't it?" |
| SpeechBrain ECAPA | 1.2 | 578 | 192-dim embedding |
| Demucs htdemucs | 0.3 | 566 | sources drums/bass/other/vocals, 44.1 kHz |
| Silero VAD | 0.1 | 523 | loaded |

Peak working set for the whole test: 1898 MiB.

**Problems found and fixed**
1. `TTS` import failed: coqui-tts needs `torchcodec` for audio I/O since PyTorch 2.9. Fixed with the `coqui-tts[codec]` extra.
2. `torchcodec` could not load `libtorchcodec_core*.dll`: the static FFmpeg build has no DLLs. Replaced it with `Gyan.FFmpeg.Shared` and added `echolingo.ffmpeg_setup.register_ffmpeg_dlls()`, which calls `os.add_dll_directory` (Python 3.8+ does not search PATH for DLLs).
3. `TTS.api` failed with `No module named 'six'`: coqui-tts uses `six` without declaring it. Added `six` to the dependencies.
4. demucs 4.1.0 downloads weights from the Hugging Face hub, not torch hub. The manifest now records `adefossez/HTDemucs` at a pinned revision and the download script checks it.
5. SpeechBrain tried to fetch `label_encoder.txt` online in offline mode because `hyperparams.yaml` sets `pretrained_path: speechbrain/spkrec-ecapa-voxceleb`. Fixed by passing `overrides={"pretrained_path": <local folder>}`.

6. XTTS-v2 generation crashed with `AttributeError: 'NoneType' object has no attribute 'get_seq_length'` in `TTS/tts/layers/xtts/gpt_inference.py`. coqui-tts 0.28.0 declares `transformers>=4.57` with no upper bound and uv picked 5.27.1, whose generation loop no longer passes `past_key_values` the way coqui-tts expects. Pinned `transformers>=4.57,<5` (resolved 4.57.6; huggingface-hub moved to 0.36.2, tokenizers to 0.22.2). Re-ran the offline load test afterwards: all models still load, same translation output.

**XTTS-v2 smoke test** (offline, built-in demo speaker "Claribel Dervla", **not a voice clone**: no consenting speaker clip yet)

| Measurement | Value |
|---|---|
| Model load | 9.0 s, RSS 3881 MiB after load |
| Run 1 | 12.8 s synthesis for 5.39 s audio, RTF 2.37, peak 0.864, RMS 0.141 |
| Run 2 | 12.7 s synthesis for 5.43 s audio, RTF 2.34, peak 0.675, RMS 0.133 |
| Peak working set | 4103 MiB |
| Whisper medium transcription of the output | "Hello, this is a quick test of the voice model running entirely on this laptop's processor." (input text matched apart from punctuation) |

Output kept locally at `data/smoke/xtts_builtin_voice_smoke.wav` (git-ignored).

**V01 result:** complete. All six models are pinned, documented and load with `HF_HUB_OFFLINE=1`. A test with the network physically disconnected is left for V03.

**Still open (V02):** no consenting Japanese speaker clip yet.

## 2026-12-15 — V03: Command-line prototype (complete)

**Fixture (clip01).** A 36.2 s public YouTube Short (Japanese coffee-ordering dialogue, MP4, H.264 720×1280 + AAC 44.1 kHz stereo), stored locally as `fixtures/private/clip01.mp4`. **Consent: not obtained.** The speakers are third parties; the user chose to use the clip for a private local experiment. Outputs are kept local and out of Git and must not be published. The V02 consent gate stays open: the portfolio demo needs a consenting speaker.

**Input analysis (measured)**
- Whisper language detection: `ja`, probability 1.00.
- Demucs: accompaniment RMS 34.7 dB below vocals, so effectively clean speech. Separation not needed (`--music` not used).
- Silero VAD: 16 speech regions. ECAPA embeddings split them into **two voices** (barista / customer): mean within-group cosine 0.58 and 0.27, between-group 0.11. The plan assumes one speaker; added `--speakers 2` (scope extension, recorded here).

**Command**
```powershell
uv run python -m echolingo.prototype fixtures/private/clip01.mp4 --speakers 2 --out jobs/clip01-run3
uv run python scripts/run_offline.py fixtures/private/clip01.mp4 --speakers 2 --out jobs/clip01-run3   # same, network blocked
```

**Runs**

| Run | Change | Synthesis stage s | XTTS inference s (attempts) | Verify ASR s | Inference RTF | Total s | End-to-end ratio | Peak RSS MiB | English WER |
|---|---|---|---|---|---|---|---|---|---|
| 1 | no verification | 100.5 (incl. load) | n/a | n/a | 3.29 (incl. load) | 162.4 | 4.48 | 4353 | 0.075 |
| 2 | per-sentence ASR verify + retry | 213.6 | 131.4 (17) | 67.8 | 3.43 | 275.7 | 7.61 | 5007 | 0.000 |
| 3 | as run 2, verify beam 1, **network blocked** | 245.3 | 156.1 (17) | 67.1 | 4.08 | 316.8 | 8.75 | 4665 | 0.000 |

Run 3 offline guard: **0 blocked connection attempts**. Runs 2 and 3 produced identical line durations (fixed seeds).

Cold vs warm: all three runs happened after the models had already been loaded earlier in the session, so they are all *warm* (weights in the OS file cache). A true cold start (after reboot) was not measured. XTTS inference speed varied between runs (RTF 3.4–4.1, compared with 2.35 in the isolated V01 smoke test) while Chrome and VS Code were using CPU in the background; the numbers above are as measured, not best-of.

**Stage timings, run 3**

| Stage | Seconds | Peak RSS MiB |
|---|---|---|
| decode | 0.2 | 222 |
| speakers (VAD + ECAPA + references) | 3.8 | 455 |
| transcribe (Whisper medium, word timestamps) | 20.0 | 2089 |
| Whisper translate baseline | 15.9 | 1628 |
| translate (opus-mt-ja-en) | 10.1 | 1012 |
| synthesise (XTTS load + 17 attempts + verification) | 245.3 | 4665 |
| assemble | 0.0 | 1693 |
| evaluate (ASR + similarity) | 20.7 | 3348 |
| export_video | 0.5 | 963 |

Memory sampled every 0.1 s over the process tree.

**Speaker similarity (run 3, raw ECAPA cosine)**

| | Generated vs held-out real clip | Held-out vs conditioning audio (same person, natural) | Different-speaker control |
|---|---|---|---|
| Speaker 0 (customer, 6.7 s reference) | 0.470 | 0.518 | 0.171 |
| Speaker 1 (barista, 11.0 s reference) | 0.501 | 0.737 | 0.171 |

**Output checks.** English voice 35.61 s, 24 kHz, peak 0.716, RMS 0.125, no clipped samples. MP4: H.264 copied + AAC English track, audio padded to 36.26 s, container comment marks the audio as AI-generated.

**Problems found**
1. Windows console (cp1252) cannot print Japanese: `UnicodeEncodeError`. The prototype now reconfigures stdout to UTF-8.
2. XTTS sometimes produces garbled or runaway takes (run 1: "Can I pay with a credit card?" became 7.5 s, heard as "Can I bidet? Can I..."; run 2: "Yes, here." became 6.4 s twice). Added a tighter duration check and per-sentence verification: Whisper transcribes each take; on a duration warning or WER > 0.2 the sentence is regenerated with a new seed (max 3) and the best take is kept.
3. Verification costs about 4 s per take whatever the beam size, because Whisper always encodes a 30 s window. Planned fix (V09): one ASR pass over the assembled audio, then regenerate only failing lines.
4. opus-mt-ja-en makes meaning errors on this dialogue: "ice cream coffee" (iced coffee), "What's your size?", "eat in the store", "sweets with me", "take your seats". Whisper's direct translation got several of these right ("iced coffee", "What size would you like?", "Can I pay by card?", "Please wait in your seat") but merged two lines and has its own errors. **Translation quality is the main open weakness** (V08 / V14).

**Still open**
- V04 human listening: resemblance, naturalness and intelligibility judged by a person.
- V02: consenting speaker clip.
