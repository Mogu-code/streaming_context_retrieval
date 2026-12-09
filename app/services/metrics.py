from __future__ import annotations
import threading
from collections import defaultdict, deque
import numpy as np


class Metrics:
    def __init__(self, window: int = 5000):
        self._lock = threading.Lock()
        self.counters: dict[str, int] = defaultdict(int)
        self.series: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self.series[name].append(value)

    def snapshot(self) -> dict:
        with self._lock:
            out = {"counters": dict(self.counters), "latency_ms": {}}
            for k, v in self.series.items():
                a = np.array(v)
                out["latency_ms"][k] = {"count": len(a), "p50": float(np.percentile(a, 50)),
                                        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
                                        "mean": float(a.mean())}
            return out
