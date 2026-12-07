# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""GPU power and memory sampling around a scoring loop, for energy and memory KPIs."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

Sample = tuple[float | None, float | None]
TIMELINE_POINTS = 200

_GPU_QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"]
_APPS_QUERY = ["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"]


def _num(value: str) -> float | None:
    text = value.strip().strip("[]")
    if text.upper() in {"", "N/A", "NOT SUPPORTED"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _total(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def parse_gpu(text: str) -> Sample:
    """Summed (power W, memory MiB) over every GPU line. ``[N/A]`` reads as None."""
    power: list[float | None] = []
    memory: list[float | None] = []
    for line in text.strip().splitlines():
        parts = line.split(",")
        if len(parts) < 2:
            continue
        power.append(_num(parts[0]))
        memory.append(_num(parts[1]))
    return _total(power), _total(memory)


def parse_apps(text: str) -> float | None:
    """Total ``used_memory`` MiB over every compute process."""
    return _total([_num(line) for line in text.strip().splitlines() if line.strip()])


def _run(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def query_gpu(run: Callable[[list[str]], str | None] = _run) -> Sample:
    """One (power W, memory MiB) reading. GB10 unified memory falls back to compute-app usage."""
    if shutil.which("nvidia-smi") is None:
        return None, None
    out = run(_GPU_QUERY)
    if out is None:
        return None, None
    power, memory = parse_gpu(out)
    if memory is None:
        apps = run(_APPS_QUERY)
        memory = parse_apps(apps) if apps is not None else None
    return power, memory


def trapezoid_j(points: list[tuple[float, float]]) -> float | None:
    """Energy in joules from (seconds, watts) points."""
    if len(points) < 2:
        return None
    return sum((t1 - t0) * (w0 + w1) / 2.0 for (t0, w0), (t1, w1) in zip(points, points[1:], strict=False))


class PowerSampler:
    """Samples GPU power and memory in a thread while the ``with`` block runs."""

    def __init__(
        self,
        interval_s: float = 0.5,
        query: Callable[[], Sample] = query_gpu,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval_s = interval_s
        self._query = query
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[tuple[float, float | None, float | None]] = []

    def _take(self) -> bool:
        try:
            power, memory = self._query()
        except Exception:  # noqa: BLE001 - sampling never breaks a run
            power, memory = None, None
        self.samples.append((self._clock(), power, memory))
        return power is not None or memory is not None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._take()

    def __enter__(self) -> PowerSampler:
        if self._take():
            self._thread = threading.Thread(target=self._loop, name="power-sampler", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._take()

    def timeline(self, max_points: int = TIMELINE_POINTS) -> list[list[float | None]] | None:
        """Evenly downsampled ``[t_s, watts, mem_gb|None]`` from the first power reading. None without power."""
        points = [(t, p, m) for t, p, m in self.samples if p is not None]
        if not points:
            return None
        if len(points) > max_points:
            last = len(points) - 1
            points = [points[round(i * last / (max_points - 1))] for i in range(max_points)]
        start = points[0][0]
        return [
            [round(t - start, 3), round(p, 3), None if m is None else round(m / 1024.0, 3)]
            for t, p, m in points
        ]

    def summary(self, completion_tokens: int | None = None) -> dict[str, Any]:
        power = [(t, p) for t, p, _ in self.samples if p is not None]
        memory = [m for _, _, m in self.samples if m is not None]
        energy = trapezoid_j(power)
        span = power[-1][0] - power[0][0] if len(power) >= 2 else 0.0
        mean_power = energy / span if energy is not None and span > 0 else None
        if mean_power is None and power:
            mean_power = sum(p for _, p in power) / len(power)
        per_1k = energy / (completion_tokens / 1000.0) if energy is not None and completion_tokens else None
        return {
            "energy_j": None if energy is None else round(energy, 3),
            "mean_power_w": None if mean_power is None else round(mean_power, 3),
            "peak_mem_gb": round(max(memory) / 1024.0, 3) if memory else None,
            "j_per_1k_tokens": None if per_1k is None else round(per_1k, 3),
            "power_samples": len(power),
        }
