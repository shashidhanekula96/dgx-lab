# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dgx_lab.api.app import create_app
from dgx_lab.jobs import Job, JobBusy, cancel_job, get_job, jobs_dir, list_jobs, submit


def test_job_succeeds_and_records_progress(tmp_path: Path) -> None:
    def work(job: Job) -> dict[str, int]:
        job.progress(1, 2, "half")
        job.log("hello")
        job.progress(2, 2, "done")
        return {"rows": 2}

    started = submit("dataset-build", "dataset:x", work, params={"id": "x"}, root=tmp_path, wait=True)
    state = get_job(started["id"], tmp_path)
    assert state["status"] == "succeeded"
    assert state["result"] == {"rows": 2}
    assert state["progress"] == {"done": 2, "total": 2, "message": "done"}
    assert state["log"] == ["hello"]
    assert state["params"] == {"id": "x"}


def test_job_failure_is_reported(tmp_path: Path) -> None:
    def work(job: Job) -> None:
        raise ValueError("bad source")

    started = submit("dataset-build", "dataset:x", work, root=tmp_path, wait=True)
    state = get_job(started["id"], tmp_path)
    assert state["status"] == "failed"
    assert "bad source" in state["error"]


def test_one_active_job_per_resource(tmp_path: Path) -> None:
    gate = threading.Event()

    def work(job: Job) -> None:
        gate.wait(5)

    first = submit("serve", "serve", work, root=tmp_path)
    try:
        with pytest.raises(JobBusy):
            submit("serve", "serve", work, root=tmp_path)
        other = submit("model-download", "model:a", lambda job: None, root=tmp_path, wait=True)
        assert get_job(other["id"], tmp_path)["status"] == "succeeded"
    finally:
        gate.set()
    for _ in range(100):
        if get_job(first["id"], tmp_path)["status"] == "succeeded":
            break
        threading.Event().wait(0.02)
    assert get_job(first["id"], tmp_path)["status"] == "succeeded"


def test_cancel_stops_at_checkpoint(tmp_path: Path) -> None:
    gate = threading.Event()

    def work(job: Job) -> None:
        gate.wait(5)
        job.raise_if_cancelled()

    started = submit("sweep", "sweep", work, root=tmp_path)
    cancel_job(started["id"], tmp_path)
    gate.set()
    for _ in range(100):
        if get_job(started["id"], tmp_path)["status"] == "cancelled":
            break
        threading.Event().wait(0.02)
    assert get_job(started["id"], tmp_path)["status"] == "cancelled"


def test_orphaned_running_job_reads_as_interrupted(tmp_path: Path) -> None:
    path = jobs_dir(tmp_path) / "20260101T000000-serve-abc123.json"
    path.write_text(json.dumps({"id": "20260101T000000-serve-abc123", "kind": "serve", "status": "running"}))
    state = get_job("20260101T000000-serve-abc123", tmp_path)
    assert state["status"] == "interrupted"
    assert [job["id"] for job in list_jobs(tmp_path, kind="serve")] == ["20260101T000000-serve-abc123"]


def test_bad_job_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        get_job("../etc", tmp_path)


def test_jobs_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    started = submit("dataset-build", "dataset:y", lambda job: {"ok": True}, wait=True)
    client = TestClient(create_app(serve_frontend=False))
    listed = client.get("/api/jobs").json()["jobs"]
    assert [job["id"] for job in listed] == [started["id"]]
    assert client.get(f"/api/jobs/{started['id']}").json()["status"] == "succeeded"
    assert client.get("/api/jobs/missing").status_code == 404
