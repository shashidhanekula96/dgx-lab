# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Background jobs for long lab work: dataset builds, weight downloads, serve swaps, sweeps.

One thread per job. State is written to ``<lab>/jobs/<id>.json`` so the UI can poll it
and a restarted server can show jobs that died with it as ``interrupted``.
"""

from __future__ import annotations

import json
import os
import threading
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.paths import data_root, ensure_data_layout

ACTIVE = {"queued", "running"}
_LOG_LINES = 200
_LOCK = threading.RLock()
_LIVE: dict[str, Job] = {}


class JobBusy(RuntimeError):
    """Another job already holds this resource."""


class JobCancelled(RuntimeError):
    """The job saw a stop request."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def jobs_dir(root: Path | None = None) -> Path:
    path = ensure_data_layout(root or data_root()) / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


class Job:
    """Handle passed to the job function. Report progress, log lines, and check for stop."""

    def __init__(
        self, job_id: str, kind: str, resource: str, params: dict[str, Any], directory: Path
    ) -> None:
        self.id = job_id
        self.kind = kind
        self.resource = resource
        self.params = params
        self._path = directory / f"{job_id}.json"
        self._log: deque[str] = deque(maxlen=_LOG_LINES)
        self._cancel = threading.Event()
        self.state: dict[str, Any] = {
            "id": job_id,
            "kind": kind,
            "resource": resource,
            "params": params,
            "status": "queued",
            "progress": {"done": 0, "total": 0, "message": ""},
            "result": None,
            "error": None,
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "pid": os.getpid(),
            "log": [],
        }

    def progress(self, done: int, total: int, message: str = "") -> None:
        self.state["progress"] = {"done": int(done), "total": int(total), "message": message}
        self._save()

    def log(self, line: str) -> None:
        self._log.append(line.rstrip("\n"))
        self.state["log"] = list(self._log)
        self._save()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def raise_if_cancelled(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled(f"{self.kind} job {self.id} stopped")

    def _save(self) -> None:
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self._path)


def _run(job: Job, fn: Callable[[Job], Any]) -> None:
    job.state["status"] = "running"
    job.state["started_at"] = _now()
    job._save()
    try:
        job.state["result"] = fn(job)
        job.state["status"] = "succeeded"
    except JobCancelled as exc:
        job.state["status"] = "cancelled"
        job.state["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - every failure is reported on the job
        job.state["status"] = "failed"
        job.state["error"] = f"{type(exc).__name__}: {exc}"
        job.log(traceback.format_exc(limit=8))
    finally:
        job.state["finished_at"] = _now()
        job._save()
        with _LOCK:
            _LIVE.pop(job.id, None)


def active_job(resource: str) -> dict[str, Any] | None:
    with _LOCK:
        for job in _LIVE.values():
            if job.resource == resource and job.state["status"] in ACTIVE:
                return dict(job.state)
    return None


def submit(
    kind: str,
    resource: str,
    fn: Callable[[Job], Any],
    *,
    params: dict[str, Any] | None = None,
    root: Path | None = None,
    wait: bool = False,
) -> dict[str, Any]:
    """Start ``fn(job)`` in a thread. One active job per resource key, e.g. ``dataset:<id>`` or ``serve``."""
    directory = jobs_dir(root)
    with _LOCK:
        running = active_job(resource)
        if running:
            raise JobBusy(f"{resource} is busy with {running['kind']} job {running['id']}")
        job_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{kind}-{uuid.uuid4().hex[:6]}"
        job = Job(job_id, kind, resource, params or {}, directory)
        _LIVE[job_id] = job
        job._save()
    thread = threading.Thread(target=_run, args=(job, fn), name=f"job-{job_id}", daemon=True)
    thread.start()
    if wait:
        thread.join()
    return dict(job.state)


def _load(path: Path) -> dict[str, Any] | None:
    # Check the live job first: a job writes its final state before leaving _LIVE, so reading the
    # file afterwards never mistakes a job that just finished for one the server lost.
    with _LOCK:
        live = _LIVE.get(path.stem)
    if live is not None:
        return dict(live.state)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if state.get("status") in ACTIVE:
        state["status"] = "interrupted"
        state["error"] = state.get("error") or "the server stopped before this job finished"
    return state


def get_job(job_id: str, root: Path | None = None) -> dict[str, Any]:
    if not job_id or "/" in job_id or job_id.startswith("."):
        raise ValueError(f"bad job id: {job_id!r}")
    state = _load(jobs_dir(root) / f"{job_id}.json")
    if state is None:
        raise FileNotFoundError(f"Unknown job: {job_id}")
    return state


def list_jobs(root: Path | None = None, *, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(jobs_dir(root).glob("*.json"), reverse=True):
        state = _load(path)
        if state is None or (kind and state.get("kind") != kind):
            continue
        out.append(state)
        if len(out) >= limit:
            break
    return out


def cancel_job(job_id: str, root: Path | None = None) -> dict[str, Any]:
    """Ask a running job to stop. The job function decides where it is safe to stop."""
    with _LOCK:
        live = _LIVE.get(job_id)
        if live is not None:
            live._cancel.set()
            return dict(live.state)
    return get_job(job_id, root)
