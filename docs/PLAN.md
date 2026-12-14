# Japanese-to-English voice dubbing — Coding agent brief

> **Scope revision (2026-12-15).** This is a portfolio project focused on the voice dubbing pipeline itself. There is **no web app**: the original section 4 (FastAPI, React, SQLite, job server) is replaced by a command-line tool. Quality of the dubbed voice and the evidence behind it are the priority. Other changes from the first draft:
> - Use Python 3.11 managed by `uv` (the ML stack does not support Python 3.14).
> - Transcribe with a larger Whisper model and translate the Japanese text with a dedicated local translation model; keep Whisper's built-in translation as a measured baseline.
> - Keep the voice model behind an adapter so XTTS-v2 (non-commercial licence) can be compared with an MIT-licensed alternative.
>
> **Scope revision 2 (2026-12-15): any major language → English.** Japanese is only the first experiment. The source language is auto-detected by Whisper (or forced with `--source-lang`), and the default translator is a local multilingual LLM (Qwen2.5-7B-Instruct, GGUF, llama.cpp) that translates the whole dialogue with context. opus-mt-ja-en remains as a Japanese-only baseline and Whisper's speech translation as a language-independent baseline. Wherever this plan says "Japanese", read "the source language". Evaluation must cover several languages, not only Japanese.

**Goal** — Build a local command-line tool that turns a short Japanese recording into intelligible English speech that sounds recognisably like the consenting speaker. Accept audio or video. Judge the project by the audio and the evidence behind it. Exact voice matching, emotion transfer and video synchronisation are outside the acceptance criteria.

**Starting state** — Assume an empty project. Inspect the assigned folder, preserve unrelated work and implement the stages below in order. Every checkbox starts open. Mark it complete only after observing the stated result. Record commands, outcomes and blockers in a progress log. Never substitute sample numbers for measurements.

## Constraints

| Decision | Requirement |
|---|---|
| Target laptop | Windows, AMD Ryzen 7 8840HS, 8 cores / 16 threads, 32 GB DDR5, integrated Radeon 780M. Design for CPU inference. |
| Budget | ₹0 for development and testing. No paid APIs, hosted inference, cloud GPUs, trials, payment cards or new hardware. |
| Inputs | One consenting adult speaker, Japanese to English, WAV, MP3 or MP4. Limit decoded input to 60 seconds and upload size to 100 MB. |
| Primary output | English speech as WAV, Japanese transcript, English translation and a downloadable evaluation report. |
| Additional output | When music separation runs, provide the isolated voice and a background remix. For MP4 input, offer the original visuals with replacement audio. |
| Execution | One job at a time, one heavy model stage at a time. Cache dependencies and model files once. Run without internet after setup. |
| Scope boundary | No training, fine-tuning, multi-speaker processing, live streaming or lip synchronisation in this release. Revisit lip sync only after audio acceptance, as a separate experiment. |

## 1. Prove feasibility before building the full pipeline

- [x] **V01 — Set up the local environment.** Create a Python environment, check FFmpeg and ffprobe, list available RAM and free disk space, and record CPU thread settings. Pin tested package and model revisions. Document download sizes, licences and any restrictions on sharing weights or outputs. Never accept licence terms for the user. Use separate environments for incompatible stages if required.
- [ ] **V02 — Establish permission and a test fixture.** Obtain a clean 10–15 second Japanese clip with permission to reproduce the voice. Use a separate utterance from the same speaker for evaluation when available. Do not pull third-party voices from public videos. If no suitable clip exists, complete synthetic I/O tests, document the missing fixture and leave the real inference gate open.
- [x] **V03 — Run a command-line prototype.** Decode audio, produce the Japanese transcript and English text, select a clean reference from the recording and generate an English WAV using a pretrained model. Save human-readable stage timings and peak memory readings. Run a second time offline with cached weights.
- [ ] **V04 — Check the result.** Play the WAV. Confirm the English is intelligible, the intended content is present and the output is neither silent nor badly clipped. Record the speaker's or authorised listener's judgement of resemblance. If nobody can listen, mark human review pending. Record cold and warm timings separately.

**Decision point** — Proceed to the full pipeline only after a real CPU run produces playable, intelligible speech. If it fails, isolate the failing component, retry with shorter input or a smaller compatible local model and document the trade-off. Do not buy compute, silently use a remote service or pass off a generic TTS voice as a clone. If blocked, leave the prototype runnable and explain exactly what remains.

### Candidate stack to test

| Step | First choice | Check before committing |
|---|---|---|
| Media handling | FFmpeg, ffprobe, SoundFile, NumPy | Validate actual streams and duration. Preserve the original audio for comparison. |
| Music separation | Demucs CPU, vocals and accompaniment | Audition on dialogue mixed with instrumental music. Watch for missing consonants, residual speech and distortion. |
| Speech regions | Silero VAD | Confirm pauses, quiet speech and silent input behave sensibly. |
| Recognition | Faster-Whisper multilingual medium (try large-v3 if CPU time allows), CPU INT8 | Avoid English-only and Turbo checkpoints. Measure CPU time per input second. |
| Translation | Dedicated local text model (e.g. opus-mt-ja-en, or a small local LLM); Whisper `translate` task as baseline | Compare candidates with chrF and a bilingual check. Record licences. |
| Cross-lingual synthesis | XTTS-v2 via the maintained `coqui-tts` package, PyTorch CPU; MIT-licensed alternative (e.g. Chatterbox or OpenVoice v2) as comparison | XTTS-v2 licence is non-commercial. Check CPU compatibility and short Japanese reference to English output. |
| Speaker comparison | SpeechBrain ECAPA-TDNN speaker embeddings | Use consistent preprocessing and sample rates. Validate with independent same-speaker examples when available. |
| Evaluation and profiling | Python timers, psutil, NumPy, jiwer, sacreBLEU | Record methods, reference availability and exclusions. |
| Interface | Command-line tool, one folder per job with a `manifest.json` | Each heavy stage runs in its own short-lived process. No web server, database, Redis, Celery or Docker. |

## 2. Build the audio pipeline

- [ ] **V05 — Validate and extract.** Inspect stream metadata, enforce the size and duration caps during decoding, reject empty or unsupported media and reject video without audio. Create a lossless working copy. Preserve the sample rate and channels needed by the separator. Create model-specific copies at each stage. Never repeatedly encode intermediate MP3 files.
- [ ] **V06 — Offer two explicit paths.** Let the user select clean speech or speech with music (a command-line flag). Bypass separation for clean speech. For music, separate vocals and accompaniment. Save the isolated voice for listening and allow a bypass flag if speech is damaged. Preserve the background for remixing. Do not describe VAD as source separation. Reject known overlapping speakers and flag uncertain input for user review.
- [ ] **V07 — Choose the speaker reference.** Find a continuous, clear speech segment with minimal music, clipping and silence. Store its start and end times. Save the chosen reference as a WAV for listening and allow manual start/end override. Use the isolated track when it sounds better. If no clean segment exists, ask for a clearer recording. Keep a held-out reference out of synthesis.
- [ ] **V08 — Recognise and translate.** Keep the Japanese transcript and English translation as separate timestamped artifacts. Preserve names, numbers and negations for review. Write both texts to files and allow the English file to be edited before synthesis (an optional review pause). Record machine translation and corrected text separately. Re-run only affected stages after edits.
- [ ] **V09 — Generate English speech.** Use zero-shot speaker conditioning without updating model weights. Split English at sentence boundaries within model limits, reuse the speaker conditioning across chunks and stitch them with natural pauses. Detect blank output, truncation, repetition and clipped peaks. Let the user rerun a failed segment.
- [ ] **V10 — Mix and export.** Always export the English voice by itself. For mixed inputs, attenuate the accompaniment under speech and check for original-dialogue leakage. Offer independent volume options. Fade or pad the background to the generated speech duration. For video, preserve the complete English speech, freeze the last frame when needed or pad the audio with silence. Show original and generated durations. Do not alter speech speed to force lip alignment.
- [ ] **V11 — Manage resources.** Run heavy stages sequentially in short-lived processes where practical. Cache weights on disk, release each model before loading the next and keep validated intermediate files while a job is active. Record per-stage peak working set, timeouts and failures. Test cancellation and recovery without leaving child processes running.

## 3. Measure quality and runtime

Use one versioned manifest with anonymised clip IDs, duration, consent status, reference boundaries, model revisions, settings, test condition and expected text where available. Keep private audio and speaker embeddings out of Git. Separate real model runs from fixture-only tests.

- [ ] **V12 — Speaker similarity.** Compute cosine similarity between speaker embeddings for the generated English voice and a clean Japanese reference. Prefer a different utterance from the conditioning clip. Report when the same sample was reused. Compare with same-speaker and consented different-speaker controls if available. Use raw scores, never a percentage of identity or proof of who someone is.
- [ ] **V13 — Intelligibility.** Transcribe the generated voice-only English audio. Compare it with the exact text sent to synthesis. Report word error rate as (substitutions + deletions + insertions) / reference word count. Document text normalisation and flag an empty reference. Include the transcripts behind each result. Automated recognition is a proxy for human understanding.
- [ ] **V14 — Translation quality.** Compare the unedited English translation with an independently verified English reference using chrF. Ask a bilingual reviewer to check meaning, names, numbers, negation and omissions. Show missing references or reviews as unavailable. Keep this score separate from synthesis intelligibility.
- [ ] **V15 — Speed and memory.** Time decoding, separation, transcription, translation, synthesis, evaluation, remixing and total execution with a monotonic clock. Compute synthesis RTF as synthesis seconds / generated speech seconds. Report end-to-end processing seconds / input seconds separately. Record peak sampled RAM for the process tree, sampling interval and hardware. Exclude user review time. Guard against zero durations.
- [ ] **V16 — Human listening.** Provide the original speech and English output side by side for listening, with a simple rating sheet. Collect separate 1–5 ratings for resemblance, naturalness and intelligibility with comments. Define 1 as poor, 3 as usable and 5 as excellent. Report number of listeners, whether they know the speaker and which languages they understand. Never generate fictional ratings.
- [ ] **V17 — Test whether music separation helps.** Mix one clean, authorised clip with a permitted instrumental track at a recorded level. Run the clean baseline, mixture with separation bypassed and the same mixture with separation enabled. Hold source excerpts, model settings and evaluation reference constant. Compare transcription, speaker similarity, intelligibility, artifacts and CPU time. For a controlled voice comparison, also hold the English script fixed. Publish at least one observed limitation.

### Results table for each run

Fill this table from actual measurements. Mark unmeasured values as unavailable with a reason. Never force a score threshold just to call a run successful.

| Condition | Similarity | English WER | Translation chrF | Synthesis seconds | Synthesis RTF | Total seconds | Peak RAM MiB | Listening notes |
|---|---|---|---|---|---|---|---|---|
| Clean original | — | — | — | — | — | — | — | — |
| Music mixed, bypass | — | — | — | — | — | — | — | — |
| Music mixed, separated | — | — | — | — | — | — | — | — |

## 4. Package the command-line tool

- [ ] **V18 — One command.** `echolingo dub <input> [--music] [--review] [--tts xtts|alt]` runs the whole pipeline. Require a `--consent` confirmation that the single speaker has authorised voice reproduction; refuse to run without it. Print limits, progress per stage and where outputs were written.
- [ ] **V19 — Job folder and resumable stages.** Each run gets its own folder with a `manifest.json` recording stage status, input hashes, timings and model revisions. A rerun skips stages whose inputs have not changed and redoes only stale ones (for example after editing the English text). Restrict all file access to the job folder. A failed stage records the error and the last successful stage.
- [ ] **V20 — Outputs and privacy.** Write original, isolated, generated and remixed tracks when available, plus transcript, translation, JSON evaluation report and MP4 where applicable. Label the English output as AI-generated in filenames and audio/video metadata. Keep logs free of transcripts and voice data. Provide a `clean` command that deletes a job's raw files, embeddings, intermediates and outputs.

**Stage order** — extract → separate (when selected) → transcribe → translate → review (optional pause) → synthesise → evaluate → export. A missing evaluation reference or a failed video export must not block the English WAV.

## 5. Acceptance and delivery

- [ ] **V21 — Automated tests.** Use pytest with deterministic fake model adapters for media validation, stage skipping and reruns, invalid references, timing formulas, zero-length audio, chunk ordering, stale outputs after edits and cleanup. Exercise real FFmpeg on synthetic fixtures. Test missing audio, silence, corrupt media, oversized uploads, model failure and cancellation. Confirm no external calls after setup.
- [ ] **V22 — Real offline smoke tests.** Complete a short clean Japanese clip and a mixed MP4 through the actual local models. Verify audible English, correct artifact labels, separate background handling and a downloadable report. Try a longer recording up to the cap only after the short tests pass. Record failures and the tested duration rather than assuming full capacity.
- [ ] **V23 — Portfolio-ready handoff.** Deliver source, pinned dependencies, model manifest, setup and cleanup scripts, Windows PowerShell commands, an architecture diagram, the measured comparison table and troubleshooting notes in the README. List exactly which models ran, which checks passed, what failed and which results still need a human. Exclude private media and unredistributable weights. Publish audio samples only with the speaker's explicit permission.

**90-second demo video** — Play the Japanese clip with music, the isolated speech, the reviewed English text, the generated English voice and remix, then show the quality and CPU cost table. Label precomputed results as such.

## Technical references

- [Whisper language and translation tasks](https://github.com/openai/whisper)
- [Faster-Whisper CPU inference](https://github.com/SYSTRAN/faster-whisper)
- [Demucs source separation](https://github.com/facebookresearch/demucs)
- [XTTS-v2 model card and licence](https://huggingface.co/coqui/XTTS-v2)
- [Coqui voice synthesis documentation](https://coqui-tts.readthedocs.io/en/latest/inference.html)
- [SpeechBrain speaker embedding model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)

**Stop here.** Finish the measured voice workflow before considering any video synchronisation work.
