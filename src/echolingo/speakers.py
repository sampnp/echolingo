"""Speech regions (Silero VAD), speaker embeddings (ECAPA-TDNN), speaker grouping
and reference-clip selection.

VAD finds *where* someone is speaking. It is not source separation: it does not
remove music or other voices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .paths import model_dir

VAD_SR = 16000
MIN_EMBED_SECONDS = 1.0     # shorter regions give unreliable embeddings
CLIP_LEVEL = 0.999


@dataclass
class Region:
    index: int
    start: float
    end: float
    speaker: int = 0
    embedding: np.ndarray | None = None

    @property
    def seconds(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {"index": self.index, "start": round(self.start, 3), "end": round(self.end, 3),
                "seconds": round(self.seconds, 3), "speaker": self.speaker}


def speech_regions(wav16: np.ndarray, min_silence_ms: int = 300) -> list[Region]:
    from silero_vad import get_speech_timestamps, load_silero_vad

    vad = load_silero_vad()
    stamps = get_speech_timestamps(torch.from_numpy(wav16), vad, sampling_rate=VAD_SR,
                                   min_silence_duration_ms=min_silence_ms, return_seconds=True)
    return [Region(i, float(s["start"]), float(s["end"])) for i, s in enumerate(stamps)]


class SpeakerEncoder:
    """ECAPA-TDNN speaker embeddings (192-dim, unit length) from 16 kHz mono audio."""

    def __init__(self) -> None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        d = str(model_dir("ecapa-voxceleb")).replace("\\", "/")
        self.model = EncoderClassifier.from_hparams(
            source=d, savedir=d, run_opts={"device": "cpu"}, local_strategy=LocalStrategy.NO_LINK,
            overrides={"pretrained_path": d},  # stay offline: hyperparams.yaml points at the Hub
        )

    def embed(self, wav16: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            e = self.model.encode_batch(torch.from_numpy(np.ascontiguousarray(wav16))[None]).squeeze().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _kmeans(x: np.ndarray, k: int, iters: int = 50) -> np.ndarray:
    """Deterministic k-means on unit vectors (farthest-point initialisation)."""
    centers = [x[0]]
    for _ in range(1, k):
        d = np.min([1 - x @ c for c in centers], axis=0)
        centers.append(x[int(np.argmax(d))])
    c = np.stack(centers)
    labels = np.full(len(x), -1, dtype=int)
    for _ in range(iters):
        new = np.argmax(x @ c.T, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):
                m = x[labels == j].mean(axis=0)
                c[j] = m / (np.linalg.norm(m) + 1e-9)
    return labels


def assign_speakers(regions: list[Region], wav16: np.ndarray, encoder: SpeakerEncoder,
                    n_speakers: int) -> dict:
    """Embed every region, group regions into ``n_speakers`` voices and report how
    distinct a two-voice split would be (used to warn about a possible second speaker)."""
    for r in regions:
        seg = wav16[int(r.start * VAD_SR):int(r.end * VAD_SR)]
        r.embedding = encoder.embed(seg)

    long_idx = [i for i, r in enumerate(regions) if r.seconds >= MIN_EMBED_SECONDS] or list(range(len(regions)))
    x_long = np.stack([regions[i].embedding for i in long_idx])

    def split_stats(k: int) -> tuple[np.ndarray, np.ndarray, dict]:
        labels_long = _kmeans(x_long, k) if k > 1 and len(x_long) >= k else np.zeros(len(x_long), dtype=int)
        centers = []
        for j in range(k):
            members = x_long[labels_long == j]
            m = members.mean(axis=0) if len(members) else x_long.mean(axis=0)
            centers.append(m / (np.linalg.norm(m) + 1e-9))
        centers = np.stack(centers)
        all_x = np.stack([r.embedding for r in regions])
        labels = np.argmax(all_x @ centers.T, axis=1)   # short regions join the nearest voice
        s = x_long @ x_long.T
        stats = {}
        if k == 2 and len(set(labels_long.tolist())) == 2:
            a, b = np.where(labels_long == 0)[0], np.where(labels_long == 1)[0]
            within = [s[np.ix_(g, g)][~np.eye(len(g), dtype=bool)].mean() for g in (a, b) if len(g) > 1]
            stats = {"within_mean": round(float(np.mean(within)), 3) if within else None,
                     "between_mean": round(float(s[np.ix_(a, b)].mean()), 3)}
        return labels, centers, stats

    two_labels, _, two_stats = split_stats(2)
    labels, centers, _ = split_stats(n_speakers)
    for r, lab in zip(regions, labels):
        r.speaker = int(lab)

    # Order speakers by first appearance so "speaker 0" is whoever talks first.
    order = []
    for r in regions:
        if r.speaker not in order:
            order.append(r.speaker)
    remap = {old: new for new, old in enumerate(order)}
    for r in regions:
        r.speaker = remap[r.speaker]

    # Flag a second voice only when the two groups are clearly different people: measured
    # different-speaker pairs score ~0.1-0.2 here, while one synthetic voice split in two scored 0.64.
    possible_second = bool(
        two_stats.get("within_mean") is not None
        and two_stats["between_mean"] < 0.35
        and two_stats["within_mean"] - two_stats["between_mean"] >= 0.2
    )
    return {
        "n_speakers_used": n_speakers,
        "two_voice_split": two_stats,
        "possible_second_speaker": possible_second,
        "speech_seconds_by_speaker": {
            str(s): round(sum(r.seconds for r in regions if r.speaker == s), 2) for s in range(n_speakers)
        },
    }


def choose_reference(regions: list[Region], audio: np.ndarray, sr: int, speaker: int,
                     max_seconds: float = 20.0, hold_out: bool = True) -> dict:
    """Pick reference regions for one speaker: clean (no clipping), long enough, longest first.
    One medium-length region is held out (never used for conditioning) for similarity scoring."""
    mine = [r for r in regions if r.speaker == speaker]

    def clipped(r: Region) -> bool:
        seg = audio[int(r.start * sr):int(r.end * sr)]
        return seg.size == 0 or float(np.mean(np.abs(seg) >= CLIP_LEVEL)) > 0.001

    candidates = [r for r in mine if r.seconds >= 0.6 and not clipped(r)]
    held_out = None
    if hold_out and len([r for r in candidates if r.seconds >= MIN_EMBED_SECONDS]) >= 3:
        long_ones = sorted([r for r in candidates if r.seconds >= MIN_EMBED_SECONDS], key=lambda r: r.seconds)
        held_out = long_ones[len(long_ones) // 2]
        candidates = [r for r in candidates if r is not held_out]

    chosen, total = [], 0.0
    for r in sorted(candidates, key=lambda r: r.seconds, reverse=True):
        if total >= max_seconds:
            break
        chosen.append(r)
        total += r.seconds
    chosen.sort(key=lambda r: r.start)
    return {"speaker": speaker, "regions": chosen, "held_out": held_out, "seconds": round(total, 2)}


def render_regions(audio: np.ndarray, sr: int, regions: list[Region], gap_seconds: float = 0.15) -> np.ndarray:
    """Concatenate regions with short silences in between."""
    gap = np.zeros(int(gap_seconds * sr), dtype=np.float32)
    parts = []
    for r in regions:
        parts += [audio[int(r.start * sr):int(r.end * sr)], gap]
    return np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)
