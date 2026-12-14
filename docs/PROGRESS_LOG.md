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

## 2026-12-15 — Multilingual pipeline and LLM translation (scope revision 2)

**Goal change (user):** any major language → English; Japanese was the first experiment.

**Changes**
- Source language auto-detected by Whisper (`--source-lang` to force). All Japanese-specific code removed.
- New default translator: Qwen2.5-7B-Instruct (official `Qwen/Qwen2.5-7B-Instruct-GGUF`, Q4_K_M, Apache-2.0, 4,683.1 MB, downloaded in 1,138 s) via `llama-cpp-python` 0.3.38 CPU wheel. The whole dialogue goes in one request; output constrained by a JSON schema (one entry per line id), temperature 0.
- `--translator qwen|whisper|opus-mt`, `--compare-translators`, `--stop-after translate`, `--asr-hint`.
- Whisper translation baseline now runs per line (aligned with dialogue lines) instead of on the whole file.
- Lines are rebuilt at sentence boundaries: same-speaker fragments separated by ≤ 0.8 s are joined when the previous one has no sentence-final punctuation.
- Second-voice warning tightened (also requires between-group cosine < 0.35) after a false alarm on a single synthetic voice (within 0.845, between 0.636).

**Synthetic multilingual fixtures.** One English paragraph (name, party size, time, negation, high chair, son) translated into es, fr, de, hi, ru, ar and spoken by XTTS-v2 built-in demo voices (not real people). First generation: es/fr/de transcribed almost perfectly; Hindi was garbled (first sentence lost the name, babble at the end). The generator now keeps the best of up to 4 takes per sentence by Whisper character error rate (CER), merges sentences shorter than 25 characters (XTTS babbles on very short inputs), and normalises text by Unicode category. Regex `\w` had stripped Devanagari vowel signs and corrupted CER. Final worst-sentence CER: hi 0.099, ru 0.074, ar 0.029.

**Language detection** (Whisper medium, all runs): es 0.99, fr 0.93, de 0.89, hi 0.95, ru 0.97, ar 0.99–1.00, ja 1.00. All correct.

**Translation comparison** (chrF vs the original English paragraph; key facts kept out of 6, using the corrected negation pattern)

| Variant | es | fr | de | hi | ru | ar | Mean chrF | Facts |
|---|---|---|---|---|---|---|---|---|
| Whisper per-line speech translation | 76.3 (5) | 71.3 (6) | 81.7 (5) | 72.5 (6) | 63.4 (5) | 70.4 (5) | 72.6 | 32/36 |
| Qwen v1: Whisper fragments as lines | 72.4 (5) | 79.9 (6) | 88.4 (6) | 60.0 (5) | 80.1 (5) | 82.5 (6) | 77.2 | 33/36 |
| Qwen v2: sentence lines + Whisper draft hint | 72.4 (6) | 71.4 (5) | 86.8 (5) | 77.2 (6) | 84.3 (5) | 82.0 (5) | 79.0 | 32/36 |
| **Qwen v3: sentence lines (default)** | 71.9 (6) | 79.8 (6) | 88.4 (6) | 65.0 (5) | 84.8 (5) | 80.7 (5) | 78.4 | 33/36 |

v1 job folders were deleted when the full evaluation was rerun; the v1 row above was measured before deletion (originally scored with a stricter negation pattern, re-scored here from the same outputs).

**Observed failure modes**
- v1 Spanish: Qwen dropped "We don't need a table next to the window" because Whisper split that line mid-sentence. Fixed by sentence lines (v2/v3 keep 6/6 facts).
- Hindi: Whisper's transcript misheard साढ़े सात ("seven-thirty") and खिड़की ("window"). Qwen on the transcript then invented "for the entire evening", "smoking section" / "cheap seat" (error propagation). With the draft hint, Hindi rose to 77.2.
- The draft hint also lets Whisper's errors in: German "halb acht" became "half past eight" (v2), Russian gained "for punch" (from Whisper's "half of the eighth punch"), and on clip01 "sweets with me" returned. Hence the hint is opt-in (`--asr-hint`).
- Whisper word confidence does not separate bad transcripts: Hindi lines averaged 0.85–0.89, overlapping correct lines elsewhere (0.72–1.00). Not usable as an automatic switch.
- Russian "половину восьмого" (7:30) is translated as "half past eight" by every variant: an idiom error by Qwen 7B.
- Whisper hallucinated "That's all for this video." on the short clip01 line はい、ここで (draft only; caught by the completeness guard).
- Caveat: one paragraph per language, so differences of a few chrF points are within noise.

**Next candidate fix for weak-ASR languages:** Whisper large-v3 for transcription (not yet tested).

**Final evaluation with the default settings** (Qwen v3, all 7 clips, `scripts/run_offline.py`, 0 blocked connection attempts in every run). Full table in [RESULTS.md](RESULTS.md), generated by `scripts/compare_runs.py`. Summary:
- English WER of the generated voice: 0.000–0.070 on synthetic clips, 0.015 on clip01.
- Speaker similarity (generated vs held-out real clip): 0.48–0.62 on synthetic voices (same-speaker controls 0.69–0.89), 0.42–0.46 on clip01 (controls 0.52, 0.74).
- XTTS inference RTF 3.05–3.75; total 143–189 s for 13–20 s synthetic inputs, 434 s for the 36 s two-speaker clip01; peak sampled RSS about 8.0–8.1 GB (Qwen 7B is now the largest model; models are still loaded one at a time).

**Bug fixed during evaluation:** WER normalisation turned "María" into "mar a" (accents dropped as non-letters), inflating Spanish WER (0.114) and causing unnecessary synthesis retries (6 attempts). Accents are now stripped with Unicode NFKD. Spanish rerun: WER 0.070, 4 attempts.

**Observed limitation (voice):** in syn-es, XTTS's take of "We don't need a table by the window" was transcribed as "We all need a table by the window". A single-word negation flip only adds ~0.05 sentence WER, below the 0.2 retry threshold, so it was accepted. Negation-sensitive checks are a candidate improvement for V09. Number formats ("seven-thirty" vs "7.30") are not normalised, so they also count as WER errors.
