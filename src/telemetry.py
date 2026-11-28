"""Layer 4 - Benchmarking & telemetry.

Wraps inference calls with time.perf_counter() and keeps a log of
latency (ms) and confidence per model execution.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Any, Callable


@dataclass
class TelemetryRecord:
    task: str
    model: str
    latency_ms: float
    confidence: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class TelemetryLogger:
    """Collects TelemetryRecord objects for one analysis session."""

    def __init__(self) -> None:
        self.records: list[TelemetryRecord] = []

    def log(self, task: str, model: str, latency_ms: float,
            confidence: float | None = None, **extra: Any) -> TelemetryRecord:
        rec = TelemetryRecord(task, model, round(latency_ms, 2),
                              None if confidence is None else round(float(confidence), 4),
                              extra)
        self.records.append(rec)
        return rec

    def run(self, task: str, model: str, fn: Callable, *args, **kwargs):
        """Run fn, log its latency, return (result, record).

        If the result is a dict with a 'confidence' key it is logged too.
        """
        result, ms = timed(fn, *args, **kwargs)
        conf = result.get("confidence") if isinstance(result, dict) else None
        return result, self.log(task, model, ms, conf)

    def to_rows(self) -> list[dict]:
        return [r.to_dict() for r in self.records]

    def clear(self) -> None:
        self.records.clear()


def timed(fn: Callable, *args, **kwargs):
    """Call fn and return (result, elapsed milliseconds)."""
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000.0
