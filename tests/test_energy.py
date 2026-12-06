# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Power sampling: nvidia-smi parsing, N/A, a missing binary, and the trapezoid."""

from __future__ import annotations

import pytest

from dgx_lab import energy
from dgx_lab.energy import PowerSampler, parse_apps, parse_gpu, query_gpu, trapezoid_j


def test_parse_gpu_sums_lines_and_reads_na() -> None:
    assert parse_gpu("10.5, 2048\n4.5, 1024\n") == (15.0, 3072.0)
    assert parse_gpu("10.53, [N/A]\n") == (10.53, None)
    assert parse_gpu("[N/A], [N/A]\n") == (None, None)
    assert parse_gpu("") == (None, None)
    assert parse_apps("6947\n1000\n") == 7947.0
    assert parse_apps("[N/A]\n") is None


def test_query_falls_back_to_compute_apps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(energy.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    calls: list[list[str]] = []

    def run(cmd: list[str]) -> str | None:
        calls.append(cmd)
        return "10.53, [N/A]\n" if "--query-gpu=power.draw,memory.used" in cmd else "6947\n"

    assert query_gpu(run) == (10.53, 6947.0)
    assert len(calls) == 2
    assert query_gpu(lambda cmd: "12.0, 4096\n") == (12.0, 4096.0)
    assert query_gpu(lambda cmd: None) == (None, None)
    assert query_gpu(lambda cmd: "1.0, [N/A]\n" if "--query-gpu=power.draw,memory.used" in cmd else None) == (
        1.0,
        None,
    )


def test_missing_binary_reports_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(energy.shutil, "which", lambda name: None)
    assert query_gpu() == (None, None)
    with PowerSampler(query=query_gpu) as sampler:
        pass
    summary = sampler.summary(1000)
    assert summary["energy_j"] is None
    assert summary["mean_power_w"] is None
    assert summary["peak_mem_gb"] is None
    assert summary["j_per_1k_tokens"] is None


def test_trapezoid() -> None:
    assert trapezoid_j([]) is None
    assert trapezoid_j([(0.0, 100.0)]) is None
    assert trapezoid_j([(0.0, 100.0), (2.0, 200.0)]) == 300.0
    assert trapezoid_j([(0.0, 0.0), (1.0, 10.0), (3.0, 10.0)]) == 25.0


def test_sampler_summary() -> None:
    readings = iter([(100.0, 1024.0), (200.0, 3072.0), (None, None), (100.0, 2048.0)])
    clock = iter([0.0, 1.0, 1.5, 2.0])
    sampler = PowerSampler(query=lambda: next(readings), clock=lambda: next(clock))
    for _ in range(4):
        sampler._take()
    summary = sampler.summary(completion_tokens=500)
    assert summary["energy_j"] == 300.0
    assert summary["mean_power_w"] == 150.0
    assert summary["peak_mem_gb"] == 3.0
    assert summary["j_per_1k_tokens"] == 600.0
    assert sampler.summary(0)["j_per_1k_tokens"] is None


def test_sampler_thread_takes_start_and_end_samples() -> None:
    ticks = iter(range(100))
    with PowerSampler(
        interval_s=60.0, query=lambda: (50.0, None), clock=lambda: float(next(ticks))
    ) as sampler:
        pass
    assert len(sampler.samples) == 2
    assert sampler.summary()["energy_j"] == 50.0
