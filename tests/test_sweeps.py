# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Sweeps: model order, one swap per model, skip_existing, cancel, failures, unsupported cells."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import echo_predictor, fake_power, make_dataset

from dgx_lab import pipeline, sweeps
from dgx_lab.api.app import create_app
from dgx_lab.jobs import Job, cancel_job, submit
from dgx_lab.tracking import write_json

MODELS = ["qwen3-8b", "laya", "deepseek-r1-qwen-7b"]


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    make_dataset(tmp_path, monkeypatch, "tickets", "categorize")
    root = make_dataset(tmp_path, monkeypatch, "qa", "extract")
    fake_power(monkeypatch)
    calls: list[tuple[str, str]] = []
    swaps: list[str] = []
    _, predictor = echo_predictor()
    real = pipeline.run_pipeline

    def scored(**kwargs: Any) -> dict[str, Any]:
        calls.append((kwargs["model_id"], kwargs["dataset_id"]))
        return real(**kwargs, predictor=predictor, decider=lambda row: str(row["reference"]))

    def swap(model_id: str, job: Any = None) -> dict[str, Any]:
        swaps.append(model_id)
        write_json(root / "serving.json", {"model_id": model_id, "load_s": 12.5})
        return {"model_id": model_id, "load_s": 12.5}

    monkeypatch.setattr(sweeps, "run_pipeline", scored)
    monkeypatch.setattr("dgx_lab.model_server.swap_model", swap)
    return {"root": root, "calls": calls, "swaps": swaps}


def _sweep(**kwargs: Any) -> dict[str, Any]:
    return submit("sweep", "pipeline", lambda job: sweeps.run_sweep(job, **kwargs), wait=True)


def _status(state: dict[str, Any]) -> dict[tuple[str, str], str]:
    return {(c["model_id"], c["dataset_id"]): c["status"] for c in state["result"]["cells"]}


def test_model_order_and_one_swap_per_model(lab: dict[str, Any]) -> None:
    state = _sweep(models=MODELS, datasets=["tickets", "qa"])
    assert state["status"] == "succeeded", state
    assert lab["calls"] == [
        ("laya", "tickets"),
        ("qwen3-8b", "tickets"),
        ("qwen3-8b", "qa"),
        ("deepseek-r1-qwen-7b", "tickets"),
        ("deepseek-r1-qwen-7b", "qa"),
    ]
    assert lab["swaps"] == ["qwen3-8b", "deepseek-r1-qwen-7b"]
    assert state["result"]["swaps"] == [
        {"model_id": "qwen3-8b", "load_s": 12.5},
        {"model_id": "deepseek-r1-qwen-7b", "load_s": 12.5},
    ]
    status = _status(state)
    assert status[("laya", "qa")] == "unsupported"
    assert sum(1 for s in status.values() if s == "done") == 5
    assert all(c.get("run_id") for c in state["result"]["cells"] if c["status"] == "done")
    assert state["progress"]["done"] == state["progress"]["total"] == 6


def test_served_model_goes_first_without_a_swap(lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dgx_lab.model_server.model_server_status",
        lambda: {"model_id": "deepseek-r1-qwen-7b", "serving": True},
    )
    state = _sweep(models=["qwen3-8b", "deepseek-r1-qwen-7b"], datasets=["tickets"])
    assert state["status"] == "succeeded", state
    assert lab["calls"] == [("deepseek-r1-qwen-7b", "tickets"), ("qwen3-8b", "tickets")]
    assert lab["swaps"] == ["qwen3-8b"]


def test_skip_existing(lab: dict[str, Any]) -> None:
    first = _sweep(models=["qwen3-8b", "laya"], datasets=["tickets"], limit=2)
    assert set(_status(first).values()) == {"done"}
    lab["calls"].clear()
    lab["swaps"].clear()
    again = _sweep(models=["qwen3-8b", "laya"], datasets=["tickets"], limit=2)
    assert set(_status(again).values()) == {"skipped"}
    assert lab["calls"] == [] and lab["swaps"] == []
    skipped = {c["model_id"]: c["run_id"] for c in again["result"]["cells"]}
    assert skipped == {c["model_id"]: c["run_id"] for c in first["result"]["cells"]}
    other_limit = _sweep(models=["qwen3-8b"], datasets=["tickets"], limit=1)
    assert _status(other_limit) == {("qwen3-8b", "tickets"): "done"}
    forced = _sweep(models=["laya"], datasets=["tickets"], limit=2, skip_existing=False)
    assert _status(forced) == {("laya", "tickets"): "done"}


def test_failing_cell_and_failed_swap_continue(lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    scored = sweeps.run_pipeline

    def flaky(**kwargs: Any) -> dict[str, Any]:
        if kwargs["dataset_id"] == "tickets" and kwargs["model_id"] == "qwen3-8b":
            raise RuntimeError("endpoint fell over")
        return scored(**kwargs)

    def bad_swap(model_id: str, job: Any = None) -> dict[str, Any]:
        if model_id == "deepseek-r1-qwen-7b":
            raise RuntimeError("compose up failed")
        return {"model_id": model_id, "load_s": 3.0}

    monkeypatch.setattr(sweeps, "run_pipeline", flaky)
    monkeypatch.setattr("dgx_lab.model_server.swap_model", bad_swap)
    state = _sweep(models=["qwen3-8b", "deepseek-r1-qwen-7b"], datasets=["tickets", "qa"])
    assert state["status"] == "succeeded", state
    cells = {(c["model_id"], c["dataset_id"]): c for c in state["result"]["cells"]}
    assert cells[("qwen3-8b", "tickets")]["status"] == "failed"
    assert "endpoint fell over" in cells[("qwen3-8b", "tickets")]["error"]
    assert cells[("qwen3-8b", "qa")]["status"] == "done"
    assert cells[("deepseek-r1-qwen-7b", "qa")]["status"] == "failed"
    assert "swap failed" in cells[("deepseek-r1-qwen-7b", "qa")]["error"]


def test_cancel_between_cells(lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    scored = sweeps.run_pipeline
    held: dict[str, Job] = {}

    def once(**kwargs: Any) -> dict[str, Any]:
        result = scored(**kwargs)
        cancel_job(held["job"].id)
        return result

    monkeypatch.setattr(sweeps, "run_pipeline", once)

    def fn(job: Job) -> dict[str, Any]:
        held["job"] = job
        return sweeps.run_sweep(job, models=["laya", "qwen3-8b"], datasets=["tickets"])

    state = submit("sweep", "pipeline", fn, wait=True)
    assert state["status"] == "cancelled"
    assert lab["calls"] == [("laya", "tickets")]
    assert lab["swaps"] == []


def test_cancel_stops_the_in_flight_run(lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    held: dict[str, Job] = {}
    seen: list[str] = []

    def endless(**kwargs: Any) -> dict[str, Any]:
        with pipeline.pipeline_lock(kwargs["root"]):
            cancel_job(held["job"].id)
            for _ in range(200):
                try:
                    pipeline._raise_if_stopped(kwargs["root"])
                except pipeline.PipelineStopped:
                    seen.append("stopped")
                    raise
                time.sleep(0.02)
        raise AssertionError("the run was never stopped")

    monkeypatch.setattr(sweeps, "run_pipeline", endless)

    def fn(job: Job) -> dict[str, Any]:
        held["job"] = job
        return sweeps.run_sweep(job, models=["laya"], datasets=["tickets"])

    state = submit("sweep", "pipeline", fn, wait=True)
    assert seen == ["stopped"]
    assert state["status"] == "cancelled"


def test_unsupported_with_prompt_and_route(lab: dict[str, Any]) -> None:
    state = _sweep(models=["laya", "qwen3-8b"], datasets=["tickets", "qa"], prompt_id="categorize-terse")
    status = _status(state)
    assert status[("laya", "tickets")] == "unsupported"
    assert status[("qwen3-8b", "qa")] == "unsupported"
    assert status[("qwen3-8b", "tickets")] == "done"

    client = TestClient(create_app(serve_frontend=False))
    assert client.post("/api/sweeps", json={"models": ["nope"], "datasets": ["tickets"]}).status_code == 400
    assert client.post("/api/sweeps", json={"models": ["laya"], "datasets": []}).status_code == 400
    started = client.post(
        "/api/sweeps",
        json={
            "cells": [{"model_id": "laya", "dataset_id": "tickets"}],
            "split": "gold",
            "skip_existing": False,
        },
    )
    assert started.status_code == 200
    job = started.json()
    assert job["kind"] == "sweep" and job["resource"] == "pipeline"
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.05)
    assert job["status"] == "succeeded", job
    assert _status(job) == {("laya", "tickets"): "done"}


def test_skip_existing_ignores_runs_with_other_generation(lab: dict[str, Any]) -> None:
    first = _sweep(models=["qwen3-8b"], datasets=["tickets"], generation={"temperature": 0.7})
    assert _status(first)[("qwen3-8b", "tickets")] == "done"
    again = _sweep(models=["qwen3-8b"], datasets=["tickets"], generation={"temperature": 0.7})
    assert _status(again)[("qwen3-8b", "tickets")] == "skipped"
    default = _sweep(models=["qwen3-8b"], datasets=["tickets"])
    assert _status(default)[("qwen3-8b", "tickets")] == "done"


def test_judge_library_is_refused(lab: dict[str, Any]) -> None:
    state = _sweep(models=["qwen3-8b"], datasets=["qa"], library_id="judge")
    assert state["status"] == "failed"
    assert "judge library is not available in sweeps" in state["error"]
    client = TestClient(create_app(serve_frontend=False))
    res = client.post("/api/sweeps", json={"models": ["qwen3-8b"], "datasets": ["qa"], "library_id": "judge"})
    assert res.status_code == 400


def test_banner_stop_cancels_the_whole_sweep(lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    real = sweeps.run_pipeline

    def stopped(**kwargs: Any) -> dict[str, Any]:
        if kwargs["model_id"] == "laya":
            raise pipeline.PipelineStopped("stopped from the banner")
        return real(**kwargs)

    monkeypatch.setattr(sweeps, "run_pipeline", stopped)
    state = _sweep(models=MODELS, datasets=["tickets"])
    assert state["status"] == "cancelled"
    assert lab["swaps"] == []


def test_stale_record_is_not_treated_as_served(lab: dict[str, Any]) -> None:
    write_json(lab["root"] / "serving.json", {"model_id": "deepseek-r1-qwen-7b"})
    state = _sweep(models=["deepseek-r1-qwen-7b"], datasets=["tickets"])
    assert state["status"] == "succeeded", state
    assert lab["swaps"] == ["deepseek-r1-qwen-7b"]
