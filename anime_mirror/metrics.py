"""Rolling fps, latency percentiles and VRAM sampling."""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]. Returns 0.0 for no data."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def choose_best(results: List[dict], target_fps: float) -> Tuple[Optional[dict], bool]:
    """Pick the benchmark result to recommend.

    If any run meets the target: the highest resolution that does (ties -> higher fps).
    Otherwise: the highest fps overall (ties -> higher resolution).
    Returns (result or None, met_target).
    """
    ok = [r for r in results if r.get("ok")]
    if not ok:
        return None, False
    meeting = [r for r in ok if r["fps"] >= target_fps]
    if meeting:
        return max(meeting, key=lambda r: (r["resolution"], r["fps"])), True
    return max(ok, key=lambda r: (r["fps"], r["resolution"])), False


class Ema:
    """Exponential moving average; `value` is None until the first sample."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.value: Optional[float] = None
        self.count = 0

    def add(self, x: float) -> float:
        self.value = x if self.value is None else self.value + self.alpha * (x - self.value)
        self.count += 1
        return self.value


class RollingFps:
    """fps over the frames displayed in the last `window_s` seconds."""

    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._t: Deque[float] = deque()

    def tick(self, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        self._t.append(now)
        while self._t and now - self._t[0] > self.window_s:
            self._t.popleft()

    @property
    def fps(self) -> float:
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0


class LatencyStats:
    """Keeps the last `maxlen` latencies (seconds) and reports ms percentiles."""

    def __init__(self, maxlen: int = 120):
        self._v: Deque[float] = deque(maxlen=maxlen)

    def add(self, seconds: float) -> None:
        self._v.append(seconds)

    @property
    def p50_ms(self) -> float:
        return percentile(list(self._v), 50) * 1000

    @property
    def p95_ms(self) -> float:
        return percentile(list(self._v), 95) * 1000

    @property
    def last_ms(self) -> float:
        return self._v[-1] * 1000 if self._v else 0.0

    def __len__(self) -> int:
        return len(self._v)


class VramMonitor:
    """Device-wide VRAM via NVML (counts TensorRT allocations, which torch can't see).

    Sampling is throttled because NVML calls cost ~0.1-1 ms.
    """

    def __init__(self, device_index: int = 0, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._last = 0.0
        self.used_mb = 0.0
        self.total_mb = 0.0
        self.peak_mb = 0.0
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._nvml = None

    @property
    def available(self) -> bool:
        return self._handle is not None

    def sample(self, force: bool = False) -> None:
        if not self.available:
            return
        now = time.perf_counter()
        if not force and now - self._last < self.interval_s:
            return
        self._last = now
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        self.used_mb = info.used / (1024 * 1024)
        self.total_mb = info.total / (1024 * 1024)
        self.peak_mb = max(self.peak_mb, self.used_mb)
