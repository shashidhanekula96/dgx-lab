# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""/api/training: options, preflight, a stub run end to end, stop and resume, rerun, delete, evaluate, verdict, guards."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from compare_helpers import make_run
from fastapi.testclient import TestClient
from training_helpers import RAW, finished_run, make_lab

from dgx_lab.api.app import create_app
from dgx_lab.jobs import active_job, get_job
from dgx_lab.training import store

STUB = {
    "name": "tuned-stub",
    "base_model": "laya",
    "trainer": "stub",
    "dataset_id": "tickets",
    "data": {"limit": 64},
    "hyper": {"epochs": 2, "micro_batch": 4, "grad_accum": 2},
    "stub": {"delay_s": 0.0},
}
SLOW = {**STUB, "stub": {"delay_s": 0.15}, "hyper": {"epochs": 4, "micro_batch": 4, "grad_accum": 2}}


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = make_lab(tmp_path, monkeypatch)
    yield root
    end = (
        time.time() + 15
    )  # the job thread outlives its worker by a moment; the next test needs the GPU key free
    while (active_job(store.TRAIN_RESOURCE) or active_job("pipeline")) and time.time() < end:
        time.sleep(0.1)


@pytest.fixture()
def api(lab: Path) -> TestClient:
    return TestClient(create_app(serve_frontend=False))


def _wait(api: TestClient, run_id: str, timeout: float = 30.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        run = api.get(f"/api/training/runs/{run_id}").json()
        if run["status"]["state"] not in store.ACTIVE_STATES:
            return run
        time.sleep(0.1)
    raise AssertionError("training run did not finish")


def _start(api: TestClient, config: dict[str, Any], **extra: Any) -> dict[str, Any]:
    response = api.post("/api/training/runs", json={"config": config, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def _wait_idle(lab: Path) -> None:
    end = time.time() + 15
    while active_job(store.TRAIN_RESOURCE) and time.time() < end:
        time.sleep(0.1)


def test_options(api: TestClient) -> None:
    body = api.get("/api/training/options").json()
    models = {m["id"]: m for m in body["models"]}
    assert models["laya"]["trainer"] == "laya" and models["laya"]["methods"] == ["full"]
    assert models["laya"]["installed"] and models["laya"]["blocker"] is None
    assert models["qwen3-8b"]["trainer"] == "lora" and models["qwen3-8b"]["methods"] == ["lora"]
    assert "no weights" in models["qwen3-8b"]["blocker"]
    assert models["jev-9b"]["trainer"] is None and "cannot be trained" in models["jev-9b"]["blocker"]
    tickets = next(d for d in body["datasets"] if d["id"] == "tickets")
    assert (
        tickets["task"] == "categorize"
        and tickets["train_rows"] == 1200
        and tickets["trainers"] == ["laya", "lora"]
    )
    assert [p["id"] for p in body["presets"]] == ["quick", "balanced", "thorough"]
    assert set(body["defaults"]) == {"laya", "lora"} and "epochs" in body["limits"]
    assert set(body["packages"]) == {"peft", "accelerate", "laya"}
    assert body["gpu"] == {"serving": None, "scoring": False, "training": None}


def test_preflight_route(api: TestClient) -> None:
    body = api.post("/api/training/preflight", json=RAW).json()
    assert (
        set(body)
        == {"ok", "blockers", "warnings", "config", "data", "estimate", "issues", "data_report", "baselines"}
        and body["ok"]
    )
    bad = api.post("/api/training/preflight", json={**RAW, "hyper": {"epochs": 0}})
    assert bad.status_code == 200 and bad.json()["ok"] is False


def test_stub_run_end_to_end(api: TestClient, lab: Path) -> None:
    started = _start(api, STUB)
    run_id = started["run"]["id"]
    assert started["job"]["kind"] == "train" and started["run"]["name"] == "tuned-stub"
    run = _wait(api, run_id)
    assert (
        run["status"]["state"] == "succeeded"
        and run["summary"]["step"] == run["summary"]["total_steps"] == 16
    )
    assert run["repro_command"] == f"dgxlab train start --run {run_id}"
    assert run["settings_label"].startswith("Full fine-tune") and run["config"]["trainer"] == "stub"
    assert run["result"]["seconds"] >= 0 and run["provenance"]["config_sha"]
    metrics = api.get(f"/api/training/runs/{run_id}/metrics").json()
    assert len(metrics["steps"]) == 16 and len(metrics["evals"]) == 2
    assert [item["id"] for item in api.get("/api/training/runs").json()] == [run_id]
    _wait_idle(lab)


def test_cancel_then_resume(api: TestClient, lab: Path) -> None:
    run_id = _start(api, SLOW)["run"]["id"]
    while api.get(f"/api/training/runs/{run_id}").json()["status"]["step"] < 3:
        time.sleep(0.05)
    cancelled = api.post(f"/api/training/runs/{run_id}/cancel").json()
    assert cancelled["run"]["id"] == run_id and cancelled["job"]["kind"] == "train"
    stopped = _wait(api, run_id)
    assert stopped["status"]["state"] == "cancelled"
    assert api.post(f"/api/training/runs/{run_id}/cancel").status_code == 409  # already stopped
    resumed = api.post(f"/api/training/runs/{run_id}/resume", json={})
    assert resumed.status_code == 200, resumed.text
    final = _wait(api, run_id, timeout=60)
    assert (
        final["status"]["state"] == "succeeded" and final["status"]["step"] == final["status"]["total_steps"]
    )
    assert api.post(f"/api/training/runs/{run_id}/resume").status_code == 409  # a finished run cannot resume
    _wait_idle(lab)


def test_rerun_names_do_not_clash(api: TestClient, lab: Path) -> None:
    first = _start(api, STUB)["run"]["id"]
    _wait(api, first)
    _wait_idle(lab)
    second = api.post(f"/api/training/runs/{first}/rerun").json()["run"]
    assert second["name"] == "tuned-stub-2" and second["id"] != first
    _wait(api, second["id"])
    _wait_idle(lab)
    third = api.post(f"/api/training/runs/{first}/rerun").json()["run"]
    assert third["name"] == "tuned-stub-3" and third["dataset_id"] == "tickets"
    _wait(api, third["id"])
    _wait_idle(lab)


def test_delete_with_preview(api: TestClient, lab: Path) -> None:
    run_id = _start(api, SLOW)["run"]["id"]
    assert api.delete(f"/api/training/runs/{run_id}").status_code == 409  # still running
    api.post(f"/api/training/runs/{run_id}/cancel")
    _wait(api, run_id)
    preview = api.delete(f"/api/training/runs/{run_id}", params={"preview": True}).json()
    assert preview["deleted"] is False and len(preview["paths"]) == 1 and Path(preview["paths"][0]).exists()
    gone = api.delete(f"/api/training/runs/{run_id}").json()
    assert (
        gone["deleted"] is True and gone["paths"] == preview["paths"] and not Path(gone["paths"][0]).exists()
    )
    assert api.get(f"/api/training/runs/{run_id}").status_code == 404
    _wait_idle(lab)


def test_error_codes(api: TestClient, lab: Path) -> None:
    unknown = "20260101T000000Z-deadbeef"
    assert (
        api.post("/api/training/runs", json={"config": {**STUB, "hyper": {"epochs": 0}}}).status_code == 400
    )
    assert api.post("/api/training/runs", json={"config": {**STUB, "base_model": "ghost"}}).status_code == 404
    assert api.post("/api/training/runs", json={"config": {**STUB, "dataset_id": "ghost"}}).status_code == 404
    clash = api.post("/api/training/runs", json={"config": {**RAW, "name": "qwen3-8b"}})
    assert clash.status_code == 409 and "already exists" in clash.json()["detail"]
    for method, path in [
        ("get", ""),
        ("get", "/metrics"),
        ("post", "/cancel"),
        ("post", "/resume"),
        ("post", "/rerun"),
        ("delete", ""),
    ]:
        assert getattr(api, method)(f"/api/training/runs/{unknown}{path}").status_code == 404, path
    assert api.get("/api/training/runs/not-a-run-id").status_code == 400
    assert api.get(f"/api/training/runs/{unknown}/verdict").status_code == 404
    assert api.post(f"/api/training/runs/{unknown}/evaluate", json={}).status_code == 404


def test_start_refuses_while_serving_unless_stop_server(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": "qwen3-8b"})
    assert api.get("/api/training/options").json()["gpu"]["serving"] == "qwen3-8b"
    refused = api.post("/api/training/runs", json={"config": STUB})
    assert (
        refused.status_code == 409
        and "qwen3-8b is being served" in refused.json()["detail"]
        and "stop_server" in refused.json()["detail"]
    )
    assert store.list_runs(lab) == []
    allowed = _start(api, STUB, stop_server=True)
    _wait(api, allowed["run"]["id"])
    _wait_idle(lab)


def test_start_refuses_while_scoring_or_training(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": True})
    scoring = api.post("/api/training/runs", json={"config": STUB})
    assert scoring.status_code == 409 and "score is running" in scoring.json()["detail"]
    monkeypatch.setattr("dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": False})
    run_id = _start(api, SLOW)["run"]["id"]
    busy = api.post("/api/training/runs", json={"config": {**STUB, "name": "second"}})
    assert busy.status_code == 409 and "already using the GPU" in busy.json()["detail"]
    api.post(f"/api/training/runs/{run_id}/cancel")
    _wait(api, run_id)
    _wait_idle(lab)


def _registered_run(lab: Path) -> str:
    """A finished run whose tuned model, ``tuned-real``, has a model card."""
    run_id = finished_run(lab, name="tuned-real")
    return run_id


def test_evaluate_starts_a_base_vs_tuned_batch(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_sweep(job: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"cells": [], "swaps": []}

    monkeypatch.setattr("dgx_lab.api.routes_training.run_sweep", fake_sweep)
    unregistered = finished_run(lab, name="never-registered")
    refused = api.post(f"/api/training/runs/{unregistered}/evaluate", json={})
    assert refused.status_code == 409 and "not registered" in refused.json()["detail"]
    run_id = _registered_run(lab)
    assert api.post(f"/api/training/runs/{run_id}/evaluate", json={"split": "train"}).status_code == 400
    job = api.post(f"/api/training/runs/{run_id}/evaluate", json={"rows": 500}).json()["job"]
    end = time.time() + 10
    while get_job(job["id"], lab)["status"] in {"queued", "running"} and time.time() < end:
        time.sleep(0.05)
    assert get_job(job["id"], lab)["status"] == "succeeded" and job["kind"] == "sweep"
    assert len(calls) == 1
    call = calls[0]
    assert call["models"] == ["laya", "tuned-real"] and call["datasets"] == ["tickets"]
    assert (call["split"], call["limit"], call["skip_existing"]) == ("test", 500, True)


def _cases(flags: list[bool]) -> list[dict[str, Any]]:
    return [
        {"id": f"c{i}", "ok": flag, "exact": flag, "f1": 1.0 if flag else 0.0} for i, flag in enumerate(flags)
    ]


def test_verdict_waits_for_both_sides_then_reports_the_delta(api: TestClient, lab: Path) -> None:
    run_id = _registered_run(lab)
    url = f"/api/training/runs/{run_id}/verdict"
    nothing = api.get(url).json()
    assert nothing["ready"] is False and "base and tuned" in nothing["reason"] and nothing["delta"] is None
    make_run(
        lab,
        "laya",
        "tickets",
        0.5,
        split="test",
        metrics={"n": 100},
        cases=_cases([True] * 50 + [False] * 50),
    )
    half = api.get(url).json()
    assert half["ready"] is False and half["base"]["model_id"] == "laya" and half["tuned"] is None
    assert half["reason"] == "Score the tuned model on test first"
    make_run(
        lab,
        "tuned-real",
        "tickets",
        0.9,
        split="test",
        metrics={"n": 100},
        cases=_cases([True] * 90 + [False] * 10),
    )
    verdict = api.get(url).json()
    assert verdict["ready"] and verdict["metric"] == "exact_match"
    assert (
        verdict["delta"] == pytest.approx(0.4)
        and verdict["significant"] is True
        and verdict["p_value"] < 0.001
    )
    assert verdict["text"] == "Tuned beats base by +40.0 points on test (p < 0.001, 100 rows)"
    assert verdict["base"]["value"] == 0.5 and verdict["tuned"]["value"] == 0.9
    assert api.get(url, params={"split": "gold"}).json()["ready"] is False
    assert api.get(url, params={"rows": "50"}).json()["ready"] is False  # nothing scored on a 50-row slice
    assert api.get(url, params={"split": "train"}).status_code == 400


def test_verdict_says_when_there_is_no_clear_difference(api: TestClient, lab: Path) -> None:
    run_id = _registered_run(lab)
    same = _cases([True, False] * 20)
    make_run(lab, "laya", "tickets", 0.5, split="test", metrics={"n": 40}, cases=same)
    make_run(lab, "tuned-real", "tickets", 0.5, split="test", metrics={"n": 40}, cases=same)
    verdict = api.get(f"/api/training/runs/{run_id}/verdict").json()
    assert verdict["ready"] and verdict["significant"] is False
    assert verdict["text"].startswith(
        "No clear difference: tuned is +0.0 points from base on test (p = 1.000, 40 rows)"
    )


def test_cli_train(lab: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from dgx_lab.cli import main

    config = tmp_path / "train.json"
    config.write_text(json.dumps(STUB), encoding="utf-8")
    assert main(["train", "start", "--config", str(config)]) == 0
    first = store.list_runs(lab)[0]
    assert first["state"] == "succeeded" and first["name"] == "tuned-stub"
    capsys.readouterr()
    assert main(["train", "list"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == first["id"]
    assert main(["train", "show", first["id"]]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert (
        shown["summary"]["id"] == first["id"]
        and shown["config"]["name"] == "tuned-stub"
        and shown["result"]["seconds"] >= 0
    )
    _wait_idle(lab)
    assert main(["train", "start", "--run", first["id"]]) == 0  # the stored config again, under a new name
    assert sorted(run["name"] for run in store.list_runs(lab)) == ["tuned-stub", "tuned-stub-2"]
    assert main(["train", "resume", first["id"]]) == 2  # a finished run cannot resume
    assert main(["train", "show", "20260101T000000Z-deadbeef"]) == 2
    _wait_idle(lab)
