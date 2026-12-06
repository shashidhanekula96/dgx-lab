# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Live view of a running score: tracker totals and the progress payload a run writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pipeline_helpers import fake_power, make_dataset
from test_concurrency import Slow

from dgx_lab import pipeline
from dgx_lab.live import RECENT_ROWS, LiveTracker
from dgx_lab.pipeline import run_pipeline


class Power:
    samples = [(0.0, 31.0, 4096.0), (0.5, 40.5, 6144.0), (1.0, None, None)]


def test_tracker_totals_and_recent_rows() -> None:
    now = [0.0]
    tracker = LiveTracker(concurrency=4, clock=lambda: now[0])
    assert tracker.snapshot()["accuracy"] is None and tracker.snapshot()["latency_ms"] is None
    now[0] = 10.0
    for index in range(12):
        tracker.add(
            {
                "id": f"r{index}",
                "prompt": "x" * 400,
                "reference": "billing",
                "prediction": "billing" if index % 4 else "refund",
                "ok": bool(index % 4),
                "latency_ms": 100.0 + index,
                "completion_tokens": 5,
                "prompt_tokens": 20,
            }
        )
    snap = tracker.snapshot(Power())
    assert snap["rows"] == 12 and snap["accuracy"] == pytest.approx(0.75)
    assert snap["latency_ms"]["last"] == 111.0 and snap["latency_ms"]["max"] == 111.0
    assert snap["latency_ms"]["p50"] == pytest.approx(105.5)
    assert snap["completion_tokens"] == 60 and snap["avg_output_tokens"] == 5.0
    assert snap["tokens_per_s"] == pytest.approx(6.0)
    assert snap["concurrency"] == 4
    assert [row["id"] for row in snap["recent"]] == [f"r{i}" for i in range(12 - RECENT_ROWS, 12)]
    assert len(snap["recent"][0]["prompt"]) <= 160 and snap["recent"][0]["prompt"].endswith("…")
    assert snap["power_w"] == 40.5 and snap["memory_gb"] == 6.0 and snap["power_trail"] == [31.0, 40.5]


@pytest.fixture()
def payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[dict[str, Any]]]:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize", rows=16)
    fake_power(monkeypatch)
    seen: list[dict[str, Any]] = []
    real = pipeline.write_progress

    def record(lab: Path, payload: dict[str, Any]) -> None:
        seen.append(payload)
        real(lab, payload)

    monkeypatch.setattr(pipeline, "write_progress", record)
    monkeypatch.setattr(pipeline, "_LIVE_INTERVAL_S", 0.0)
    return root, seen


@pytest.mark.parametrize("concurrency", [1, 4])
def test_progress_carries_live_details(payloads: tuple[Path, list[dict[str, Any]]], concurrency: int) -> None:
    root, seen = payloads
    run_pipeline(
        model_id="qwen3-8b",
        dataset_id="tickets",
        root=root,
        predictor=Slow(delay_s=0.001),
        generation={"concurrency": concurrency, "thinking": False},
    )
    first = seen[0]
    assert first["total"] == 0 or first.get("task")  # the very first write is the starting marker
    scoring = [item for item in seen if item.get("live")]
    last = scoring[-1]
    assert last["done"] == 16 and last["live"]["rows"] == 16
    assert last["live"]["concurrency"] == concurrency
    assert last["live"]["latency_ms"]["p95"] > 0 and last["live"]["completion_tokens"] == 32
    assert last["task"] == "categorize" and last["concurrency"] == concurrency
    assert "thinking off" in last["settings_label"] and last["mode"] == "endpoint"
    assert len(last["live"]["recent"]) == RECENT_ROWS


def test_writes_are_throttled(
    payloads: tuple[Path, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, seen = payloads
    monkeypatch.setattr(pipeline, "_LIVE_INTERVAL_S", 3600.0)
    run_pipeline(model_id="qwen3-8b", dataset_id="tickets", root=root, predictor=Slow(delay_s=0.0))
    live = [item for item in seen if item.get("live")]
    assert 1 <= len(live) <= 2 and live[-1]["done"] == 16
