"""Command-line prototype: a recording in any language Whisper supports -> English speech
in the speaker's own voice, with stage timings and peak memory.

Usage:
    uv run python -m echolingo.prototype INPUT [--source-lang xx] [--translator qwen|whisper|opus-mt]
        [--compare-translators] [--speakers 1|2] [--music] [--review]

Everything runs offline on CPU. Models are loaded one at a time and released
before the next stage starts.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import re
import sys
import unicodedata
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from . import media
from .ffmpeg_setup import register_ffmpeg_dlls
from .languages import language_name
from .paths import PROJECT_ROOT, configure_caches, go_offline, load_manifest
from .profiling import Profiler, safe_ratio

AI_LABEL = "AI-generated"
LINE_PAUSE = 0.25        # seconds between sentences inside one line
TURN_GAP = 0.30          # minimum silence between consecutive English lines
MERGE_GAP = 0.8          # join same-speaker fragments separated by at most this pause (s)
SENTENCE_END = (".", "!", "?", "。", "！", "？", "।", "؟", "…", "\"", "」", "』")


class PipelineError(RuntimeError):
    """The run cannot continue (no speech, unsupported translator for this language...)."""


def _setup(threads: int) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    configure_caches()
    go_offline()
    register_ffmpeg_dlls()
    import torch

    torch.set_num_threads(threads)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _words_to_lines(segments: list[dict], regions, n_speakers: int) -> list[dict]:
    """Turn Whisper segments into dialogue lines, splitting a segment where the speaker changes."""
    def speaker_at(t0: float, t1: float) -> int:
        best, best_overlap, nearest, nearest_d = 0, 0.0, 0, 1e9
        for r in regions:
            ov = min(t1, r.end) - max(t0, r.start)
            if ov > best_overlap:
                best, best_overlap = r.speaker, ov
            d = min(abs(t0 - r.end), abs(t1 - r.start))
            if d < nearest_d:
                nearest, nearest_d = r.speaker, d
        return best if best_overlap > 0 else nearest

    lines: list[dict] = []
    for seg in segments:
        words = seg["words"] or [{"start": seg["start"], "end": seg["end"], "word": seg["text"]}]
        current = None
        for w in words:
            spk = speaker_at(w["start"], w["end"]) if n_speakers > 1 else 0
            if current is None or spk != current["speaker"]:
                if current:
                    lines.append(current)
                current = {"speaker": spk, "start": w["start"], "end": w["end"], "src": ""}
            current["end"] = w["end"]
            current["src"] += w["word"]
        if current:
            lines.append(current)
    for i, ln in enumerate(lines):
        ln["id"] = i
        ln["src"] = ln["src"].strip()
        ln["start"], ln["end"] = round(ln["start"], 3), round(ln["end"], 3)
    kept = [ln for ln in lines if ln["src"]]
    # Whisper segments often break mid-sentence. Join a line to the previous one when the
    # same person keeps talking, the pause is short and the previous line has no sentence end.
    merged: list[dict] = []
    for ln in kept:
        prev = merged[-1] if merged else None
        if (prev and prev["speaker"] == ln["speaker"] and ln["start"] - prev["end"] <= MERGE_GAP
                and not prev["src"].rstrip().endswith(SENTENCE_END)):
            joiner = "" if not prev["src"] or not ln["src"] or ln["src"][0] in "、，," else " "
            prev["src"] = (prev["src"] + joiner + ln["src"]).strip()
            prev["end"] = ln["end"]
        else:
            merged.append(dict(ln))
    for i, ln in enumerate(merged):
        ln["id"] = i
    return merged


def _normalise_en(text: str) -> str:
    """Lowercase, strip accents (María -> maria), drop punctuation. Numbers are not normalised,
    so "seven-thirty" vs "7.30" still counts as a difference."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import torch
    import torchaudio.functional as F

    if sr_in == sr_out:
        return wav
    return F.resample(torch.from_numpy(wav), sr_in, sr_out).numpy()


def run(args: argparse.Namespace) -> int:
    _setup(args.threads)
    prof = Profiler(interval=0.1)
    warnings: list[str] = []
    src = Path(args.input).resolve()
    job = Path(args.out) if args.out else PROJECT_ROOT / "jobs" / f"{src.stem[:24]}-{datetime.now():%Y%m%d-%H%M%S}"
    job = job.resolve()
    (job / "audio").mkdir(parents=True, exist_ok=True)
    print(f"Job folder: {job}")
    report: dict = {"input": src.name, "job": str(job), "settings": vars(args).copy(),
                    "started": datetime.now().isoformat(timespec="seconds")}

    # 1. Validate and decode -------------------------------------------------
    with prof.stage("decode"):
        info = media.validate(src)
        if info["over_duration_cap"]:
            warnings.append(f"Input is {info['container_seconds']}s; only the first "
                            f"{media.MAX_INPUT_SECONDS:.0f}s are processed.")
        original = media.extract_audio(src, job / "audio" / "original.wav")   # lossless, original rate/channels
        mono16 = media.extract_audio(src, job / "audio" / "mono16k.wav", sample_rate=16000, channels=1)
        decoded = media.check_decoded(original)
    report["media"] = {**info, **decoded}
    input_seconds = decoded["decoded_seconds"]

    # 2. Optional music separation -------------------------------------------
    analysis_src = original
    accompaniment = None
    if args.music:
        with prof.stage("separate"):
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            model = get_model("htdemucs").eval()
            x, sr = sf.read(str(original), dtype="float32", always_2d=True)
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            xt = torch.from_numpy(x.T.copy())
            if sr != model.samplerate:
                xt = torch.from_numpy(_resample(xt.numpy(), sr, model.samplerate))
            with torch.inference_mode():
                out = apply_model(model, xt[None], device="cpu", split=True, overlap=0.25, progress=False)[0]
            voc = out[model.sources.index("vocals")]
            acc = out.sum(0) - voc
            sf.write(str(job / "audio" / "vocals.wav"), voc.T.numpy(), model.samplerate)
            sf.write(str(job / "audio" / "accompaniment.wav"), acc.T.numpy(), model.samplerate)
            analysis_src = job / "audio" / "vocals.wav"
            accompaniment = job / "audio" / "accompaniment.wav"
            mono16 = media.extract_audio(analysis_src, job / "audio" / "vocals_mono16k.wav", 16000, 1)
            del model, out, xt
            gc.collect()

    # 3. Speech regions, speakers and reference clips ------------------------
    with prof.stage("speakers"):
        from .speakers import SpeakerEncoder, assign_speakers, choose_reference, render_regions, speech_regions

        wav16, _ = media.read_mono(mono16)
        regions = speech_regions(wav16)
        if not regions:
            raise media.MediaError("No speech detected.")
        encoder = SpeakerEncoder()
        spk_info = assign_speakers(regions, wav16, encoder, args.speakers)
        if spk_info["possible_second_speaker"] and args.speakers == 1:
            warnings.append("The recording seems to contain a second voice "
                            f"(two-voice split: {spk_info['two_voice_split']}). Rerun with --speakers 2 "
                            "to dub each voice separately.")
        audio_ref, ref_sr = media.read_mono(analysis_src)
        references = {}
        for s in range(args.speakers):
            ref = choose_reference(regions, audio_ref, ref_sr, s)
            if not ref["regions"]:
                raise media.MediaError(f"No clean speech found for speaker {s}; a clearer recording is needed.")
            ref_wav = _resample(render_regions(audio_ref, ref_sr, ref["regions"]), ref_sr, 22050)
            ref_path = job / "reference" / f"speaker{s}_reference.wav"
            ref_path.parent.mkdir(exist_ok=True)
            sf.write(str(ref_path), ref_wav, 22050)
            held_path = None
            if ref["held_out"] is not None:
                h = ref["held_out"]
                held_path = job / "reference" / f"speaker{s}_heldout.wav"
                sf.write(str(held_path), wav16[int(h.start * 16000):int(h.end * 16000)], 16000)
            if ref["seconds"] < 6:
                warnings.append(f"Speaker {s} reference is only {ref['seconds']}s; resemblance may suffer.")
            references[s] = {"path": ref_path, "held_out_path": held_path, "seconds": ref["seconds"],
                             "regions": [r.as_dict() for r in ref["regions"]],
                             "held_out": ref["held_out"].as_dict() if ref["held_out"] else None}
    _write_json(job / "speakers.json", {"regions": [r.as_dict() for r in regions], **spk_info,
                                        "references": {k: {kk: str(vv) if isinstance(vv, Path) else vv
                                                           for kk, vv in v.items()} for k, v in references.items()}})

    # 4. Transcription in the source language (auto-detected) ---------------
    with prof.stage("transcribe"):
        from .asr import load_whisper, transcribe, whisper_translate_lines

        whisper = load_whisper(args.threads)
        tr = transcribe(whisper, mono16, args.source_lang)
    lang = tr["language"]
    print(f"  source language: {language_name(lang)} ({lang}, p={tr['language_probability']}"
          f"{', forced' if tr['language_forced'] else ''})")
    if lang == "en":
        warnings.append("Source language detected as English; the output is a re-voiced English track.")
    lines = _words_to_lines(tr["segments"], regions, args.speakers)
    if not lines:
        raise PipelineError("No words were recognised in the speech.")
    _write_json(job / "transcript_source.json", {**tr, "lines": lines})

    # 5. Translation into English --------------------------------------------
    # With --asr-hint, Whisper's per-line speech translation is given to Qwen as a "draft" to
    # cross-check, because the transcript can contain recognition errors.
    translators = [args.translator] + ([t for t in ("qwen", "whisper", "opus-mt") if t != args.translator]
                                       if args.compare_translators else [])
    if "opus-mt" in translators and lang != "ja":
        if args.translator == "opus-mt":
            raise PipelineError(f"--translator opus-mt only supports Japanese, but the source is {lang}.")
        translators.remove("opus-mt")
    candidates: dict[str, list[str]] = {}
    if "whisper" in translators or ("qwen" in translators and args.asr_hint):
        with prof.stage("translate_whisper"):
            wav16_lines, _ = media.read_mono(mono16)
            candidates["whisper"] = whisper_translate_lines(whisper, wav16_lines, lines, lang)
    del whisper
    gc.collect()
    if "qwen" in translators:
        with prof.stage("translate_qwen"):
            from .llm_translate import QwenTranslator

            qwen = QwenTranslator(args.threads)
            candidates["qwen"] = qwen.translate_lines(
                [{"id": ln["id"], "speaker": ln["speaker"], "text": ln["src"],
                  **({"draft": candidates["whisper"][i]} if args.asr_hint else {})}
                 for i, ln in enumerate(lines)], lang)
            del qwen
            gc.collect()
        if "whisper" in candidates:
            for i, ln in enumerate(lines):
                q, w = candidates["qwen"][i], candidates["whisper"][i]
                if len(w.split()) >= 5 and len(q.split()) < 0.6 * len(w.split()):
                    warnings.append(f"Line {ln['id']}: the LLM translation is much shorter than Whisper's draft; "
                                    f"content may be missing (qwen: {q!r}; whisper: {w!r}).")
    if "opus-mt" in translators:
        with prof.stage("translate_opus-mt"):
            from .mt import MarianTranslator

            marian = MarianTranslator()
            candidates["opus-mt"] = marian.translate([ln["src"] for ln in lines])
            del marian
            gc.collect()
    for i, ln in enumerate(lines):
        ln["en_candidates"] = {name: cand[i] for name, cand in candidates.items()}
        ln["en_machine"] = candidates[args.translator][i]
        ln["en"] = ln["en_machine"]
    _write_json(job / "translations.json", {"source_language": lang, "used": args.translator,
                                            "lines": [{"id": ln["id"], "src": ln["src"], **ln["en_candidates"]}
                                                      for ln in lines]})
    edit_path = job / "english_lines.json"
    _write_json(edit_path, [{"id": ln["id"], "speaker": ln["speaker"], "src": ln["src"],
                             "en_machine": ln["en_machine"], "en": ln["en"]} for ln in lines])
    for ln in lines:
        print(f"  [{ln['start']:6.2f}] S{ln['speaker']}  {ln['src']}  ->  {ln['en']}")

    if args.stop_after == "translate":
        _write_json(job / "report.json", {**report, "source_language": lang, "lines": lines,
                                          "stages": prof.as_dicts(), "warnings": warnings,
                                          "stopped_after": "translate"})
        for w in warnings:
            print("  -", w)
        print(f"\nStopped after translation. Job folder: {job}")
        return 0

    if args.review:  # user review time is excluded from stage timings
        input(f"\nEdit the \"en\" fields in {edit_path} if needed, save, then press Enter to synthesise... ")
        edited = {e["id"]: e for e in json.loads(edit_path.read_text(encoding="utf-8"))}
        for ln in lines:
            ln["en"] = edited.get(ln["id"], ln)["en"].strip()

    # 6. Voice-cloned English synthesis --------------------------------------
    import jiwer

    from .tts_xtts import OUTPUT_SR, XttsVoice, check_speech, split_sentences

    with prof.stage("synthesise") as st:
        tts = XttsVoice(args.threads)
        t_cond = time.perf_counter()
        cond = {s: tts.condition([references[s]["path"]]) for s in references}
        cond_seconds = time.perf_counter() - t_cond
        pause = np.zeros(int(LINE_PAUSE * OUTPUT_SR), dtype=np.float32)
        (job / "tts").mkdir(exist_ok=True)
        verifier, tts_only_seconds, verify_seconds = None, 0.0, 0.0
        if args.verify:  # small extra RAM (~1 GB) buys automatic retries of bad takes
            from .asr import load_whisper, transcribe_english

            verifier = load_whisper(args.threads)
        for ln in lines:
            parts, ln["attempts"] = [], []
            for k, sentence in enumerate(split_sentences(ln["en"])):
                best = None
                for attempt in range(args.max_attempts if verifier else 1):
                    seed = args.seed + ln["id"] * 100 + k * 10 + attempt
                    t_syn = time.perf_counter()
                    wav = tts.synthesize(sentence, cond[ln["speaker"]], seed=seed, temperature=args.temperature)
                    tts_only_seconds += time.perf_counter() - t_syn
                    issues = check_speech(wav, sentence)
                    wer = None
                    if verifier is not None:
                        t_ver = time.perf_counter()
                        heard = transcribe_english(verifier, _resample(wav, OUTPUT_SR, 16000), beam_size=1)
                        verify_seconds += time.perf_counter() - t_ver
                        ref_n = _normalise_en(sentence)
                        wer = round(jiwer.wer(ref_n, _normalise_en(heard) or "<empty>"), 3) if ref_n else None
                    ln["attempts"].append({"sentence": k, "seed": seed, "seconds": round(len(wav) / OUTPUT_SR, 2),
                                           "issues": issues, "wer": wer})
                    score = (len(issues), wer if wer is not None else 0.0)
                    if best is None or score < best[0]:
                        best = (score, wav, issues)
                    if not issues and (wer is None or wer <= args.accept_wer):
                        break
                _, wav, issues = best
                for w in issues:
                    warnings.append(f"Line {ln['id']} sentence {k}: {w}")
                if best[0][1] > args.accept_wer:
                    warnings.append(f"Line {ln['id']} sentence {k}: best take still has WER {best[0][1]} "
                                    f"after {args.max_attempts} attempts")
                parts += [wav, pause]
            ln_wav = np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)
            ln["tts_seconds"] = round(len(ln_wav) / OUTPUT_SR, 3)
            sf.write(str(job / "tts" / f"line{ln['id']:03d}_S{ln['speaker']}.wav"), ln_wav, OUTPUT_SR)
            ln["_wav"] = ln_wav
            print(f"  line {ln['id']:2d}: {ln['tts_seconds']:.2f}s  tries={len(ln['attempts'])}  {ln['en']}")
        del tts, cond, verifier
        gc.collect()
    synth_seconds = st.seconds if st.seconds else None

    # 7. Assemble: keep each line near its original start, never change speed
    with prof.stage("assemble"):
        placed, cursor = [], 0.0
        for ln in lines:
            start = max(ln["start"], cursor + (TURN_GAP if placed else 0.0))
            placed.append((start, ln["_wav"]))
            ln["en_start"] = round(start, 3)
            cursor = start + len(ln["_wav"]) / OUTPUT_SR
        total = int(np.ceil(cursor * OUTPUT_SR)) + int(0.3 * OUTPUT_SR)
        voice = np.zeros(total, dtype=np.float32)
        for start, wav in placed:
            i = int(start * OUTPUT_SR)
            voice[i:i + len(wav)] += wav
        peak = float(np.abs(voice).max()) if voice.size else 0.0
        if peak > 0.95:
            voice *= 0.95 / peak
        out_dir = job / "output"
        out_dir.mkdir(exist_ok=True)
        voice_path = out_dir / f"english_voice_{AI_LABEL}.wav"
        sf.write(str(voice_path), voice, OUTPUT_SR)
        generated_speech_seconds = sum(ln["tts_seconds"] for ln in lines)
        final_audio = voice_path
        if accompaniment is not None:
            acc, acc_sr = sf.read(str(accompaniment), dtype="float32", always_2d=True)
            v44 = _resample(voice, OUTPUT_SR, acc_sr)
            n = max(len(v44), len(acc))
            mix = np.zeros((n, acc.shape[1]), dtype=np.float32)
            mix[:len(acc)] += 0.5 * acc            # constant -6 dB; ducking comes in V10
            mix[:len(v44)] += v44[:, None]
            mix *= min(1.0, 0.95 / max(1e-9, float(np.abs(mix).max())))
            final_audio = out_dir / f"english_remix_{AI_LABEL}.wav"
            sf.write(str(final_audio), mix, acc_sr)

    # 8. Quick evaluation (full metrics come in V12-V15) ---------------------
    evaluation: dict = {}
    with prof.stage("evaluate"):
        import jiwer

        from .asr import load_whisper, transcribe_english
        from .speakers import cosine

        whisper = load_whisper(args.threads)
        hyp = transcribe_english(whisper, voice_path)
        del whisper
        gc.collect()
        ref_text = " ".join(ln["en"] for ln in lines)
        ref_n, hyp_n = _normalise_en(ref_text), _normalise_en(hyp)
        evaluation["intelligibility"] = {
            "reference_text_sent_to_tts": ref_text, "asr_of_generated_audio": hyp,
            "wer": round(jiwer.wer(ref_n, hyp_n), 3) if ref_n else None,
            "normalisation": "lowercase, punctuation removed, whitespace collapsed",
            "asr_model": "faster-whisper medium int8 (same model family as the pipeline: a proxy, not a human)",
        }
        sim = {}
        for s, ref in references.items():
            gen = np.concatenate([ln["_wav"] for ln in lines if ln["speaker"] == s] or [np.zeros(1)])
            gen16 = _resample(gen, OUTPUT_SR, 16000)
            e_gen = encoder.embed(gen16)
            ref_wav, ref_wav_sr = media.read_mono(ref["path"])      # the exact conditioning audio
            e_ref = encoder.embed(_resample(ref_wav, ref_wav_sr, 16000))
            entry = {"generated_vs_conditioning_audio": round(cosine(e_gen, e_ref), 3)}
            if ref["held_out_path"]:
                held, _ = media.read_mono(ref["held_out_path"])
                e_held = encoder.embed(held)
                entry["generated_vs_heldout"] = round(cosine(e_gen, e_held), 3)
                entry["heldout_vs_conditioning_audio (natural same-speaker control)"] = round(cosine(e_held, e_ref), 3)
            sim[f"speaker{s}"] = entry
        if len(references) == 2 and all(r["held_out_path"] for r in references.values()):
            a, b = (encoder.embed(media.read_mono(references[s]["held_out_path"])[0]) for s in (0, 1))
            sim["control: speaker0_heldout_vs_speaker1_heldout (different speakers)"] = round(cosine(a, b), 3)
        evaluation["speaker_similarity"] = {
            "scores": sim, "method": "cosine similarity of ECAPA-TDNN embeddings at 16 kHz mono; raw scores, "
            "not a probability or proof of identity",
        }
        del encoder
        gc.collect()

    # 9. Export video ---------------------------------------------------------
    if info["has_video"] and not args.no_video:
        with prof.stage("export_video"):
            try:
                report["video_export"] = media.mux_video(
                    src, final_audio, job / "output" / f"dubbed_english_{AI_LABEL}.mp4",
                    "English audio is AI-generated (XTTS-v2 voice clone) - EchoLingo")
            except media.MediaError as e:   # never block the audio result
                warnings.append(f"Video export failed: {e}")

    # 10. Report --------------------------------------------------------------
    for ln in lines:
        ln.pop("_wav", None)
    manifest = load_manifest()
    report.update({
        "finished": datetime.now().isoformat(timespec="seconds"),
        "hardware": {"cpu": platform.processor(), "threads": args.threads},
        "models": {k: manifest[k].get("revision", manifest[k].get("package_version")) for k in
                   ("whisper-medium", "xtts-v2", "ecapa-voxceleb", "silero-vad")
                   + tuple({"qwen": "qwen2.5-7b-instruct", "opus-mt": "opus-mt-ja-en"}[t]
                           for t in candidates if t != "whisper")
                   + (("htdemucs",) if args.music else ())},
        "source_language": lang,
        "source_language_probability": tr["language_probability"],
        "speakers": spk_info,
        "references": {s: {k: v for k, v in r.items() if not k.endswith("path")} for s, r in references.items()},
        "lines": lines,
        "stages": prof.as_dicts(),
        "timing": {
            "input_seconds": input_seconds,
            "generated_speech_seconds": round(generated_speech_seconds, 3),
            "synthesis_seconds_incl_model_load": synth_seconds,
            "conditioning_seconds": round(cond_seconds, 2),
            "xtts_inference_seconds_all_attempts": round(tts_only_seconds, 2),
            "verification_asr_seconds": round(verify_seconds, 2),
            "synthesis_attempts": sum(len(ln["attempts"]) for ln in lines),
            "synthesis_rtf_inference_only": safe_ratio(tts_only_seconds,
                                                       sum(a["seconds"] for ln in lines for a in ln["attempts"])),
            "synthesis_rtf_incl_model_load": safe_ratio(synth_seconds or 0, generated_speech_seconds),
            "total_seconds_excl_review": prof.total_seconds(),
            "end_to_end_ratio": safe_ratio(prof.total_seconds(), input_seconds),
        },
        "memory": {"peak_sampled_rss_mib": max(s["peak_rss_mib"] for s in prof.as_dicts()),
                   "peak_working_set_mib (OS)": prof.peak_working_set_mib(),
                   "sampling_interval_s": prof.interval},
        "evaluation": evaluation,
        "warnings": warnings,
    })
    _write_json(job / "report.json", report)
    _write_markdown(job / "report.md", report)
    print("\nWarnings:" if warnings else "\nNo warnings.")
    for w in warnings:
        print("  -", w)
    print(f"\nEnglish voice: {voice_path}\nReport: {job / 'report.md'}")
    return 0


def _write_markdown(path: Path, r: dict) -> None:
    t, m, ev = r["timing"], r["memory"], r["evaluation"]
    rows = "\n".join(f"| {s['stage']} | {s['seconds']:.2f} | {s['peak_rss_mib']:.0f} | {s['status']} |"
                     for s in r["stages"])
    lines = "\n".join(f"| {ln['id']} | S{ln['speaker']} | {ln['start']:.2f} | {ln['src']} | {ln['en']} |"
                      for ln in r["lines"])
    sims = "\n".join(f"- {k}: {v}" for k, v in ev["speaker_similarity"]["scores"].items())
    path.write_text(f"""# EchoLingo run report

Input: `{r['input']}` ({t['input_seconds']} s decoded), source language `{r['source_language']}`, translator `{r['settings']['translator']}`. English output is **AI-generated**.

## Stage timings

| Stage | Seconds | Peak RSS MiB | Status |
|---|---|---|---|
{rows}

- Total (excluding review): {t['total_seconds_excl_review']} s; end-to-end ratio {t['end_to_end_ratio']} (processing s / input s)
- Generated speech: {t['generated_speech_seconds']} s; synthesis stage RTF incl. model load and verification: {t['synthesis_rtf_incl_model_load']}
- XTTS inference only: {t['xtts_inference_seconds_all_attempts']} s over {t['synthesis_attempts']} attempts, RTF {t['synthesis_rtf_inference_only']}; verification ASR {t['verification_asr_seconds']} s
- Peak sampled RSS: {m['peak_sampled_rss_mib']} MiB (interval {m['sampling_interval_s']} s); OS peak working set: {m['peak_working_set_mib (OS)']} MiB

## Lines

| # | Speaker | Start s | Source | English |
|---|---|---|---|---|
{lines}

## Quick evaluation (preliminary)

- English WER (Whisper ASR of the generated voice vs. text sent to TTS): {ev['intelligibility']['wer']}
- ASR heard: "{ev['intelligibility']['asr_of_generated_audio']}"
- Speaker similarity (raw cosine, ECAPA):
{sims}

## Warnings

{chr(10).join('- ' + w for w in r['warnings']) or 'None'}
""", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EchoLingo prototype: speech in any language -> English in the same voice")
    p.add_argument("input", help="WAV, MP3, M4A or MP4 file (max 60 s, 100 MB)")
    p.add_argument("--out", help="job folder (default: jobs/<name>-<timestamp>)")
    p.add_argument("--source-lang", default=None,
                   help="source language code (e.g. ja, es, hi); default: auto-detect")
    p.add_argument("--translator", choices=["qwen", "whisper", "opus-mt"], default="qwen",
                   help="qwen: local LLM, any language, context-aware (default); whisper: Whisper speech "
                        "translation per line; opus-mt: Japanese only")
    p.add_argument("--asr-hint", action="store_true",
                   help="give Qwen Whisper's speech translation as a draft to cross-check; helps when the "
                        "transcript is poor (measured: Hindi), hurts when the draft is wrong (German, Russian)")
    p.add_argument("--compare-translators", action="store_true",
                   help="also run the other translators and save all candidates side by side")
    p.add_argument("--speakers", type=int, choices=[1, 2], default=1, help="number of voices to dub (default 1)")
    p.add_argument("--music", action="store_true", help="separate vocals from background music first")
    p.add_argument("--review", action="store_true", help="pause to edit the English text before synthesis")
    p.add_argument("--stop-after", choices=["translate"], help="stop early (e.g. to check translations)")
    p.add_argument("--no-video", action="store_true", help="skip MP4 export")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip the per-sentence ASR check and automatic retries")
    p.add_argument("--max-attempts", type=int, default=3, help="synthesis attempts per sentence when verifying")
    p.add_argument("--accept-wer", type=float, default=0.2, help="accept a take at or below this per-sentence WER")
    p.add_argument("--temperature", type=float, default=None, help="XTTS sampling temperature (default: model config)")
    args = p.parse_args(argv)
    try:
        return run(args)
    except (media.MediaError, PipelineError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
