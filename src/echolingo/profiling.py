"""Stage timing and peak-memory sampling.

Each pipeline stage runs inside ``Profiler.stage(name)``. Time is measured with
a monotonic clock (``time.perf_counter``). Memory is the resident set size
(on Windows: the working set) of this process plus all its child processes,
sampled by a background thread every ``interval`` seconds, so the reported peak
is a *sampled* peak: a spike shorter than the interval can be missed.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

MIB = 2**20


def tree_rss_bytes(proc: psutil.Process) -> int:
    """Resident memory of a process and all of its descendants."""
    total = 0
    try:
        total += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


@dataclass
class StageRecord:
    stage: str
    seconds: float
    peak_rss_mib: float
    status: str = "ok"
    error: str | None = None


@dataclass
class Profiler:
    interval: float = 0.1
    stages: list[StageRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._proc = psutil.Process()
        self._t_start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        peak = tree_rss_bytes(self._proc)
        stop = threading.Event()

        def sample() -> None:
            nonlocal peak
            while not stop.wait(self.interval):
                peak = max(peak, tree_rss_bytes(self._proc))

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        print(f"[{name}] ...", flush=True)
        record = StageRecord(stage=name, seconds=0.0, peak_rss_mib=0.0)
        try:
            yield record
        except BaseException as e:
            record.status = "failed"
            record.error = f"{type(e).__name__}: {e}"
            raise
        finally:
            record.seconds = round(time.perf_counter() - t0, 2)
            stop.set()
            sampler.join()
            peak = max(peak, tree_rss_bytes(self._proc))
            record.peak_rss_mib = round(peak / MIB, 1)
            self.stages.append(record)
            print(f"[{name}] {record.status} in {record.seconds:.1f}s, peak {record.peak_rss_mib:.0f} MiB", flush=True)

    def total_seconds(self) -> float:
        return round(time.perf_counter() - self._t_start, 2)

    def peak_working_set_mib(self) -> float | None:
        """OS-tracked lifetime peak of this process (Windows only)."""
        info = self._proc.memory_info()
        peak = getattr(info, "peak_wset", None)
        return round(peak / MIB, 1) if peak else None

    def as_dicts(self) -> list[dict]:
        return [r.__dict__.copy() for r in self.stages]


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """numerator / denominator, or None when the denominator is zero or negative."""
    return round(numerator / denominator, 3) if denominator and denominator > 0 else None
