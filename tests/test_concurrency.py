# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Concurrent endpoint scoring: order, stop, errors, progress, throughput fields and the new stored detail."""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pipeline_helpers import chat_server, fake_power, make_dataset, mock_endpoint

from dgx_lab import pipeline
from dgx_lab.pipeline import PipelineStopped, run_pipeline
from dgx_lab.run_details import run_details
from dgx_lab.tracking import list_runs, load_cases, load_run, read_json, run_dir

ROWS = 24


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize", rows=ROWS)
    fake_power(monkeypatch)
    return root


class Slow:
    """Predictor that sleeps a little, answers with the row id, and tracks requests in flight."""

    def __init__(self, delay_s: float = 0.02, fail_on: str | None = None, on_call: Any = None) -> None:
        self.delay_s = delay_s
        self.fail_on = fail_on
        self.on_call = on_call
        self.calls = 0
        self.in_flight = 0
        self.peak = 0
        self._lock = threading.Lock()

    def __call__(self, runner: str, row: dict[str, Any], **kwargs: Any) -> tuple[str, float, int, int]:
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            calls = self.calls
        try:
            if self.on_call is not None:
                self.on_call(calls)
            if row["id"] == self.fail_on:
                raise httpx.HTTPStatusError(
                    "boom", request=httpx.Request("POST", "http://127.0.0.1"), response=httpx.Response(500)
                )
            started = time.perf_counter()
            time.sleep(self.delay_s * random.uniform(0.5, 1.5))
            return str(row["id"]), (time.perf_counter() - started) * 1000.0, 2, 10
        finally:
            with self._lock:
                self.in_flight -= 1


def _run(lab: Path, predictor: Any, concurrency: int | None = None, **kwargs: Any) -> dict[str, Any]:
    generation = {"concurrency": concurrency} if concurrency is not None else None
    return run_pipeline(
        model_id="qwen3-8b",
        dataset_id="tickets",
        root=lab,
        predictor=predictor,
        generation=generation,
        **kwargs,
    )


def test_order_preserved_and_requests_overlap(lab: Path) -> None:
    slow = Slow()
    run = _run(lab, slow, concurrency=8)
    cases = load_cases(run_dir(run["run_id"], lab))
    assert [case["prediction"] for case in cases] == [f"tickets-gold-{i}" for i in range(ROWS)]
    assert [case["id"] for case in cases] == [f"tickets-gold-{i}" for i in range(ROWS)]
    assert slow.peak > 1 and slow.peak <= 8


def test_concurrency_one_runs_serially_with_identical_results(lab: Path) -> None:
    serial = Slow(delay_s=0.0)
    first = _run(lab, serial)
    again = _run(lab, Slow(delay_s=0.0), concurrency=1)
    assert serial.peak == 1
    strip = lambda cases: [{k: v for k, v in case.items() if k != "latency_ms"} for case in cases]  # noqa: E731
    assert strip(load_cases(run_dir(first["run_id"], lab))) == strip(
        load_cases(run_dir(again["run_id"], lab))
    )
    metas = [load_run(run["run_id"], lab)["meta"] for run in (first, again)]
    assert metas[0]["config_sha"] == metas[1]["config_sha"]
    assert "concurrency" not in metas[0]["generation"]


def test_config_sha_and_label_differ_by_concurrency(lab: Path) -> None:
    one = load_run(_run(lab, Slow(delay_s=0.0))["run_id"], lab)["meta"]
    eight = load_run(_run(lab, Slow(delay_s=0.0), concurrency=8)["run_id"], lab)["meta"]
    assert one["config_sha"] != eight["config_sha"]
    assert eight["generation"]["concurrency"] == 8
    assert eight["settings_label"].endswith("concurrency 8")
    assert one["settings_label"].endswith("concurrency 1")


def test_progress_counts_up_to_total(lab: Path) -> None:
    seen: list[tuple[int, int, str]] = []
    _run(
        lab,
        Slow(delay_s=0.005),
        concurrency=4,
        on_progress=lambda done, total, phase: seen.append((done, total, phase)),
    )
    scoring = [done for done, total, _ in seen if total == ROWS]
    assert scoring[-1] == ROWS
    assert scoring == sorted(scoring)


def test_stop_mid_run_cancels_the_rest(lab: Path) -> None:
    def stop(calls: int) -> None:
        if calls == 4:
            pipeline.request_stop(lab)

    slow = Slow(delay_s=0.05, on_call=stop)
    with pytest.raises(PipelineStopped):
        _run(lab, slow, concurrency=2)
    assert slow.calls < ROWS
    assert list_runs(lab) == []
    assert pipeline.pipeline_progress(lab)["active"] is False


def test_request_error_fails_the_run(lab: Path) -> None:
    slow = Slow(delay_s=0.02, fail_on="tickets-gold-5")
    with pytest.raises(httpx.HTTPStatusError):
        _run(lab, slow, concurrency=4)
    assert slow.calls < ROWS
    assert list_runs(lab) == []


def test_throughput_fields_recorded(lab: Path) -> None:
    run = _run(lab, Slow(delay_s=0.03), concurrency=8)
    profile = read_json(run_dir(run["run_id"], lab) / "profile.json")
    assert profile["concurrency"] == 8
    assert profile["scoring_wall_s"] > 0 and profile["rows_per_s"] > 0
    timing = run_details(run["run_id"], lab)["timing"]
    assert timing["concurrency"] == 8 and timing["parallelism"] > 1.5
    assert not any("one at a time" in line["text"] for line in timing["diagnosis"])


def test_http_limits_follow_concurrency() -> None:
    assert pipeline._http_limits(1) is pipeline._HTTP_LIMITS
    assert pipeline._http_limits(32).max_connections == 32
    assert pipeline._http_limits(500).max_connections == 64


def test_real_predict_path_stores_raw_request_and_power(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent, transport = chat_server(content="<think>tickets are billing</think>billing", completion_tokens=7)
    mock_endpoint(monkeypatch, transport)
    run = run_pipeline(
        model_id="deepseek-r1-qwen-7b",
        dataset_id="tickets",
        root=lab,
        limit=6,
        system_prompt="Label it.",
        generation={"temperature": 0.1, "concurrency": 3},
    )
    assert len(sent) == 6 and all("concurrency" not in body for body in sent)
    cases = load_cases(run_dir(run["run_id"], lab))
    assert cases[0]["prediction"] == "billing"
    assert cases[0]["raw_prediction"] == "<think>tickets are billing</think>billing"
    profile = read_json(run_dir(run["run_id"], lab) / "profile.json")
    example = profile["request_example"]
    assert example["messages"][0] == {"role": "system", "content": "Label it."}
    assert example["messages"][1] == {"role": "user", "content": cases[0]["prompt"]}
    assert example["params"] == {"model": "deepseek-r1-qwen-7b", "max_tokens": 1024, "temperature": 0.1}
    assert "test-token" not in str(example)
    assert profile["power_timeline"] and profile["power_timeline"][0] == [0.0, 100.0, 2.0]
