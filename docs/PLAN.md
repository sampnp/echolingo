# Japanese-to-English voice dubbing — Coding agent brief

**Goal** — Build a local application that turns a short Japanese recording into intelligible English speech that sounds recognisably like the consenting speaker. Accept audio or video. Judge the project by the audio and the evidence behind it. Exact voice matching, emotion transfer and video synchronisation are outside the acceptance criteria.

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

## 1. Prove feasibility before writing the web app

- [ ] **V01 — Set up the local environment.** Create a Python environment, check FFmpeg and ffprobe, list available RAM and free disk space, and record CPU thread settings. Pin tested package and model revisions. Document download sizes, licences and any restrictions on sharing weights or outputs. Never accept licence terms for the user. Use separate environments for incompatible stages if required.
- [ ] **V02 — Establish permission and a test fixture.** Obtain a clean 10–15 second Japanese clip with permission to reproduce the voice. Use a separate utterance from the same speaker for evaluation when available. Do not pull third-party voices from public videos. If no suitable clip exists, complete synthetic I/O tests, document the missing fixture and leave the real inference gate open.
- [ ] **V03 — Run a command-line prototype.** Decode audio, produce the Japanese transcript and English text, select a clean reference from the recording and generate an English WAV using a pretrained model. Save human-readable stage timings and peak memory readings. Run a second time offline with cached weights.
- [ ] **V04 — Check the result.** Play the WAV. Confirm the English is intelligible, the intended content is present and the output is neither silent nor badly clipped. Record the speaker's or authorised listener's judgement of resemblance. If nobody can listen, mark human review pending. Record cold and warm timings separately.

**Decision point** — Proceed to full application development only after a real CPU run produces playable, intelligible speech. If it fails, isolate the failing component, retry with shorter input or a smaller compatible local model and document the trade-off. Do not buy compute, silently use a remote service or pass off a generic TTS voice as a clone. If blocked, leave the prototype runnable and explain exactly what remains.

### Candidate stack to test

| Step | First choice | Check before committing |
|---|---|---|
| Media handling | FFmpeg, ffprobe, SoundFile, NumPy | Validate actual streams and duration. Preserve the original audio for comparison. |
| Music separation | Demucs CPU, vocals and accompaniment | Audition on dialogue mixed with instrumental music. Watch for missing consonants, residual speech and distortion. |
| Speech regions | Silero VAD | Confirm pauses, quiet speech and silent input behave sensibly. |
| Recognition and translation | Faster-Whisper multilingual small, CPU INT8 | Run Japanese transcription and direct speech-to-English translation separately. Avoid English-only and Turbo checkpoints for this task. |
| Cross-lingual synthesis | XTTS-v2 via a compatible Coqui TTS package, PyTorch CPU | Check the model licence, CPU compatibility and short Japanese reference to English output. |
| Speaker comparison | SpeechBrain ECAPA-TDNN speaker embeddings | Use consistent preprocessing and sample rates. Validate with independent same-speaker examples when available. |
| Evaluation and profiling | Python timers, psutil, NumPy, jiwer, sacreBLEU | Record methods, reference availability and exclusions. |
| Interface | FastAPI, React, SQLite, local files | Keep the CPU worker separate from HTTP requests. No Redis, Celery or Docker dependency needed here. |

## 2. Build the audio pipeline

- [ ] **V05 — Validate and extract.** Inspect stream metadata, enforce the size and duration caps during decoding, reject empty or unsupported media and reject video without audio. Create a lossless working copy. Preserve the sample rate and channels needed by the separator. Create model-specific copies at each stage. Never repeatedly encode intermediate MP3 files.
- [ ] **V06 — Offer two explicit paths.** Let the user select clean speech or speech with music. Bypass separation for clean speech. For music, separate vocals and accompaniment. Give the user an isolated-voice preview and a bypass control if speech is damaged. Preserve the background for remixing. Do not describe VAD as source separation. Reject known overlapping speakers and flag uncertain input for user review.
- [ ] **V07 — Choose the speaker reference.** Find a continuous, clear speech segment with minimal music, clipping and silence. Store its start and end times. Allow preview and manual adjustment. Use the isolated track when it sounds better. If no clean segment exists, ask for a clearer recording. Keep a held-out reference out of synthesis.
- [ ] **V08 — Recognise and translate.** Keep the Japanese transcript and English translation as separate timestamped artifacts. Preserve names, numbers and negations for review. Show both texts and allow English edits before synthesis. Record machine translation and corrected text separately. Re-run only affected stages after edits.
- [ ] **V09 — Generate English speech.** Use zero-shot speaker conditioning without updating model weights. Split English at sentence boundaries within model limits, reuse the speaker conditioning across chunks and stitch them with natural pauses. Detect blank output, truncation, repetition and clipped peaks. Let the user rerun a failed segment.
- [ ] **V10 — Mix and export.** Always export the English voice by itself. For mixed inputs, attenuate the accompaniment under speech and check for original-dialogue leakage. Offer independent volume controls. Fade or pad the background to the generated speech duration. For video, preserve the complete English speech, freeze the last frame when needed or pad the audio with silence. Show original and generated durations. Do not alter speech speed to force lip alignment.
- [ ] **V11 — Manage resources.** Run heavy stages sequentially in short-lived processes where practical. Cache weights on disk, release each model before loading the next and keep validated intermediate files while a job is active. Record per-stage peak working set, timeouts and failures. Test cancellation and recovery without leaving child processes running.

## 3. Measure quality and runtime

Use one versioned manifest with anonymised clip IDs, duration, consent status, reference boundaries, model revisions, settings, test condition and expected text where available. Keep private audio and speaker embeddings out of Git. Separate real model runs from fixture-only tests.

- [ ] **V12 — Speaker similarity.** Compute cosine similarity between speaker embeddings for the generated English voice and a clean Japanese reference. Prefer a different utterance from the conditioning clip. Report when the same sample was reused. Compare with same-speaker and consented different-speaker controls if available. Use raw scores, never a percentage of identity or proof of who someone is.
- [ ] **V13 — Intelligibility.** Transcribe the generated voice-only English audio. Compare it with the exact text sent to synthesis. Report word error rate as (substitutions + deletions + insertions) / reference word count. Document text normalisation and flag an empty reference. Include the transcripts behind each result. Automated recognition is a proxy for human understanding.
- [ ] **V14 — Translation quality.** Compare the unedited English translation with an independently verified English reference using chrF. Ask a bilingual reviewer to check meaning, names, numbers, negation and omissions. Show missing references or reviews as unavailable. Keep this score separate from synthesis intelligibility.
- [ ] **V15 — Speed and memory.** Time decoding, separation, transcription, translation, synthesis, evaluation, remixing and total execution with a monotonic clock. Compute synthesis RTF as synthesis seconds / generated speech seconds. Report end-to-end processing seconds / input seconds separately. Record peak sampled RAM for the process tree, sampling interval and hardware. Exclude user review time. Guard against zero durations.
- [ ] **V16 — Human listening.** Provide an A/B player for the original speech and English output. Collect separate 1–5 ratings for resemblance, naturalness and intelligibility with comments. Define 1 as poor, 3 as usable and 5 as excellent. Report number of listeners, whether they know the speaker and which languages they understand. Never generate fictional ratings.
- [ ] **V17 — Test whether music separation helps.** Mix one clean, authorised clip with a permitted instrumental track at a recorded level. Run the clean baseline, mixture with separation bypassed and the same mixture with separation enabled. Hold source excerpts, model settings and evaluation reference constant. Compare transcription, speaker similarity, intelligibility, artifacts and CPU time. For a controlled voice comparison, also hold the English script fixed. Publish at least one observed limitation.

### Results table for each run

Fill this table from actual measurements. Mark unmeasured values as unavailable with a reason. Never force a score threshold just to call a run successful.

| Condition | Similarity | English WER | Translation chrF | Synthesis seconds | Synthesis RTF | Total seconds | Peak RAM MiB | Listening notes |
|---|---|---|---|---|---|---|---|---|
| Clean original | — | — | — | — | — | — | — | — |
| Music mixed, bypass | — | — | — | — | — | — | — | — |
| Music mixed, separated | — | — | — | — | — | — | — | — |

## 4. Build the local application

- [ ] **V18 — Upload and review.** Serve a localhost-only interface. Ask the uploader to confirm the speaker has authorised voice reproduction. Require confirmation of a single speaker. Show limits, source language, music selection, audio previews and English text review. Reject an unconfirmed upload before processing.
- [ ] **V19 — Job control.** Store job metadata in SQLite. Use a single background worker and polling. Expose create, status, review, synthesise, cancel, download and delete operations. Use generated file IDs, validate ownership and restrict paths to the job folder. Reject invalid state changes. A repeated start must not spawn a duplicate worker.
- [ ] **V20 — Results and privacy.** Display original, isolated, generated and remixed tracks when available. Show stage timings, warnings and downloadable WAV, text, JSON evaluation and video where applicable. Clearly label the English output as AI-generated in the UI, filenames and export metadata. Keep logs free of transcripts and voice data. Delete raw files, embeddings, intermediate media and outputs on request or after a documented local expiry.

**Job states** — queued → extracting → separating when selected → transcribing → translating → awaiting review → synthesising → evaluating → exporting → complete. Allow failed and cancelled states. Preserve the last successful stage and explain how to retry. Do not block an audio download when a secondary metric lacks a reference or video export fails.

## 5. Acceptance and delivery

- [ ] **V21 — Automated tests.** Use pytest with deterministic adapters for media validation, job transitions, invalid references, timing formulas, zero-length audio, chunk ordering, stale outputs after edits and cleanup. Exercise real FFmpeg on synthetic fixtures. Test missing audio, silence, corrupt media, oversized uploads, model failure and cancellation. Confirm no external calls after setup.
- [ ] **V22 — Real offline smoke tests.** Complete a short clean Japanese clip and a mixed MP4 through the actual local models. Verify audible English, correct artifact labels, separate background handling and a downloadable report. Try a longer recording up to the cap only after the short tests pass. Record failures and the tested duration rather than assuming full capacity.
- [ ] **V23 — Handoff.** Deliver source, pinned dependencies, model manifest, setup and cleanup scripts, Windows PowerShell commands, architecture diagram, API examples, measured comparison table and troubleshooting notes. List exactly which models ran, which checks passed, what failed and which results still need a human. Exclude private media and unredistributable weights.

**90-second demo** — Play the Japanese clip with music, preview isolated speech, show the reviewed English text, play the generated English voice and remix, then compare quality and CPU costs. Use precomputed results clearly labelled as such if processing takes longer than the demo.

## Technical references

- [Whisper language and translation tasks](https://github.com/openai/whisper)
- [Faster-Whisper CPU inference](https://github.com/SYSTRAN/faster-whisper)
- [Demucs source separation](https://github.com/facebookresearch/demucs)
- [XTTS-v2 model card and licence](https://huggingface.co/coqui/XTTS-v2)
- [Coqui voice synthesis documentation](https://coqui-tts.readthedocs.io/en/latest/inference.html)
- [SpeechBrain speaker embedding model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)

**Stop here.** Finish the measured voice workflow before considering any video synchronisation work.
