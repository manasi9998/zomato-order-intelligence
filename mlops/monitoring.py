"""Service metrics kept in memory: a counter, a gauge and a latency distribution.

- counter: total predictions and total errors
- gauge:   share of the last 100 cancel-risk predictions that were flagged
- latency: distribution of request latencies in milliseconds (P50 / P95 / P99)
"""
import threading
from collections import deque

import numpy as np


class Metrics:
    def __init__(self, window=100):
        self._lock = threading.Lock()
        self.total_predictions = 0           # counter
        self.total_errors = 0                # counter
        self._flags = deque(maxlen=window)   # gauge source: last `window` cancel-risk flags
        self._latencies = []                 # distribution

    def record_prediction(self, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self._latencies.append(float(latency_ms))
            if flagged is not None:
                self._flags.append(int(bool(flagged)))

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    def flagged_share(self):
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self):
        with self._lock:
            lat = np.array(self._latencies)
        if lat.size == 0:
            return {"count": 0, "p50": None, "p95": None, "p99": None}
        return {"count": int(lat.size), "p50": float(np.percentile(lat, 50)),
                "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99))}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100_cancel_predictions": self.flagged_share(),
                "latency_ms": self.latency_percentiles()}

    def reset(self):
        with self._lock:
            self.total_predictions = self.total_errors = 0
            self._flags.clear()
            self._latencies.clear()


METRICS = Metrics()
