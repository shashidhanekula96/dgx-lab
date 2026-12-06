# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""What a running score looks like so far: accuracy, latency, tokens, GPU power and the latest rows."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from dgx_lab.scoring import _percentile

RECENT_ROWS = 8
POWER_TRAIL = 60
PROMPT_CHARS = 160
ANSWER_CHARS = 80


def _clip(value: object, limit: int) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class LiveTracker:
    """Thread-safe running totals for one score. Concurrent requests report into it as they finish."""

    def __init__(self, *, concurrency: int = 1, clock: Any = time.monotonic) -> None:
        self.concurrency = max(int(concurrency), 1)
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()
        self._latencies: list[float] = []
        self._recent: deque[dict[str, Any]] = deque(maxlen=RECENT_ROWS)
        self._correct = 0
        self._scored = 0
        self._completion_tokens = 0
        self._prompt_tokens = 0

    def add(self, case: dict[str, Any]) -> None:
        ok = case.get("ok")
        latency = float(case.get("latency_ms") or 0.0)
        with self._lock:
            self._latencies.append(latency)
            self._scored += 1
            self._correct += 1 if ok else 0
            self._completion_tokens += int(case.get("completion_tokens") or 0)
            self._prompt_tokens += int(case.get("prompt_tokens") or 0)
            self._recent.append(
                {
                    "id": case.get("id"),
                    "prompt": _clip(case.get("prompt"), PROMPT_CHARS),
                    "reference": _clip(case.get("reference"), ANSWER_CHARS),
                    "prediction": _clip(case.get("prediction"), ANSWER_CHARS),
                    "ok": None if ok is None else bool(ok),
                    "latency_ms": round(latency, 1),
                }
            )

    def snapshot(self, sampler: Any | None = None) -> dict[str, Any]:
        with self._lock:
            latencies = sorted(self._latencies)
            scored = self._scored
            body: dict[str, Any] = {
                "rows": scored,
                "accuracy": round(self._correct / scored, 4) if scored else None,
                "concurrency": self.concurrency,
                "latency_ms": (
                    {
                        "mean": round(sum(latencies) / scored, 1),
                        "p50": round(_percentile(latencies, 0.5), 1),
                        "p95": round(_percentile(latencies, 0.95), 1),
                        "max": round(latencies[-1], 1),
                        "last": round(self._latencies[-1], 1),
                    }
                    if scored
                    else None
                ),
                "completion_tokens": self._completion_tokens,
                "prompt_tokens": self._prompt_tokens,
                "avg_output_tokens": round(self._completion_tokens / scored, 1) if scored else None,
                "recent": list(self._recent),
            }
        wall = self._clock() - self._started
        body["tokens_per_s"] = (
            round(body["completion_tokens"] / wall, 1) if wall > 0 and body["completion_tokens"] else None
        )
        body["power_w"], body["memory_gb"], body["power_trail"] = _power(sampler)
        return body


def _power(sampler: Any | None) -> tuple[float | None, float | None, list[float]]:
    samples = list(getattr(sampler, "samples", None) or [])
    watts = [round(power, 1) for _, power, _ in samples if power is not None]
    memory = next((mem for _, _, mem in reversed(samples) if mem is not None), None)
    return (
        watts[-1] if watts else None,
        None if memory is None else round(memory / 1024.0, 2),
        watts[-POWER_TRAIL:],
    )
