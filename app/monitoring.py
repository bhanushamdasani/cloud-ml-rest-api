"""In-memory latency and error-rate monitoring for environment comparison."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque


class ServiceMonitor:
    """Thread-safe tracker for request counts, error rates, and latency percentiles."""

    def __init__(self, environment: str = "local", max_samples: int = 5000) -> None:
        self.environment = environment
        self._start_time = time.monotonic()
        self._lock = threading.Lock()
        self._total_requests = 0
        self._error_count = 0
        self._latencies_ms: Deque[float] = deque(maxlen=max_samples)

    def record(self, latency_ms: float, status_code: int) -> None:
        """Record a completed HTTP request's latency and status."""
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._error_count += 1
            self._latencies_ms.append(latency_ms)

    def snapshot(self) -> dict:
        """Return aggregated metrics for /metrics."""
        with self._lock:
            total = self._total_requests
            errors = self._error_count
            samples = sorted(self._latencies_ms)

        error_rate = round((errors / total) * 100.0, 2) if total > 0 else 0.0
        if samples:
            n = len(samples)
            avg = sum(samples) / n
            p50 = samples[int(0.50 * (n - 1))]
            p95 = samples[int(0.95 * (n - 1))]
            p99 = samples[int(0.99 * (n - 1))]
            max_lat = samples[-1]
        else:
            avg = p50 = p95 = p99 = max_lat = 0.0

        return {
            "environment": self.environment,
            "uptime_seconds": round(time.monotonic() - self._start_time, 2),
            "total_requests": total,
            "error_count": errors,
            "error_rate_percent": error_rate,
            "latency_ms": {
                "avg": round(avg, 3),
                "p50": round(p50, 3),
                "p95": round(p95, 3),
                "p99": round(p99, 3),
                "max": round(max_lat, 3),
            },
        }
