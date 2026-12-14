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
