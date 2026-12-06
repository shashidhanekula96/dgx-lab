"""Training runs on disk: ``<lab>/training/<id>/`` with config, status, metrics, log, result and checkpoints."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.paths import assert_under, data_root, ensure_data_layout
from dgx_lab.tracking import RUN_ID_RE, new_run_id, read_json, write_json

STATES = ("queued", "running", "succeeded", "failed", "cancelled", "interrupted")
ACTIVE_STATES = {"queued", "running"}
PHASES = ("preparing", "training", "evaluating", "saving", "merging", "registering", "done")
TRAIN_RESOURCE = "gpu"  # jobs.py exclusivity key: training, serving swaps and scoring never overlap
_THREAD_LOCK = threading.RLock()  # flock is per open file; this keeps threads in one process in line too
QUEUED_TTL_S = 300  # a queued run with no worker after this long is treated as dead
MAX_POINTS = 600  # step lines returned to the UI; longer runs are thinned evenly


def training_dir(root: Path | None = None) -> Path:
    path = ensure_data_layout(root or data_root()) / "training"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_path(run_id: str, root: Path | None = None) -> Path:
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"Invalid training run id: {run_id}")
    return training_dir(root) / run_id


def now() -> str:
    return datetime.now(UTC).isoformat()


def create(config: dict[str, Any], provenance: dict[str, Any], root: Path | None = None) -> str:
    """Make the run folder and freeze ``config`` and ``provenance`` in it. Returns the run id."""
    run_id = new_run_id(config)
    path = run_path(run_id, root)
    path.mkdir(parents=True)
    write_json(path / "config.json", {"config": config, "provenance": provenance})
    write_json(
        path / "status.json",
        {
            "id": run_id,
            "state": "queued",
            "phase": "preparing",
            "step": 0,
            "total_steps": 0,
            "epoch": 0.0,
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
            "error": None,
            "pid": None,
            "best": None,
            "result_model_id": None,
            "job_id": None,
        },
    )
    return run_id


def read_status(run_id: str, root: Path | None = None) -> dict[str, Any]:
    path = run_path(run_id, root) / "status.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown training run: {run_id}")
    status = read_json(path)
    if (
        status.get("state") in ACTIVE_STATES
        and not _alive(status.get("pid"))
        and status.get("pid") is not None
    ):
        # The worker died without writing a final state (crash, kill, reboot).
        status = {
            **status,
            "state": "interrupted",
            "error": status.get("error") or "the training process stopped unexpectedly",
        }
    elif (
        status.get("state") == "queued"
        and status.get("pid") is None
        and _age_s(status.get("created_at")) > QUEUED_TTL_S
    ):
        status = {
            **status,
            "state": "interrupted",
            "error": "the run never started (the server stopped first)",
        }
    return status


def _age_s(stamp: Any) -> float:
    try:
        return (datetime.now(UTC) - datetime.fromisoformat(str(stamp))).total_seconds()
    except ValueError:
        return 0.0


@contextmanager
def _status_lock(path: Path) -> Iterator[None]:
    """Serialize read-modify-write of status.json between the server and the worker process."""
    with _THREAD_LOCK, path.with_name(".status.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def update_status(run_id: str, root: Path | None = None, **changes: Any) -> dict[str, Any]:
    path = run_path(run_id, root) / "status.json"
    with _status_lock(path):
        status = {**read_json(path), **changes}
        tmp = path.with_name(f".status.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(status, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return status


def read_config(run_id: str, root: Path | None = None) -> dict[str, Any]:
    path = run_path(run_id, root) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"Unknown training run: {run_id}")
    return read_json(path)


def read_result(run_id: str, root: Path | None = None) -> dict[str, Any] | None:
    path = run_path(run_id, root) / "result.json"
    return read_json(path) if path.exists() else None


def append_metric(run_id: str, line: dict[str, Any], root: Path | None = None) -> None:
    with (run_path(run_id, root) / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True, default=str) + "\n")


def read_metrics(run_id: str, root: Path | None = None) -> dict[str, Any]:
    """``{"steps": [...], "evals": [...]}``. Step lines are thinned to MAX_POINTS; every eval is kept."""
    path = run_path(run_id, root) / "metrics.jsonl"
    steps: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(raw)
            except ValueError:
                continue  # a half-written last line
            (evals if line.get("kind") == "eval" else steps).append(line)
    if len(steps) > MAX_POINTS:
        last = len(steps) - 1
        steps = [steps[round(i * last / (MAX_POINTS - 1))] for i in range(MAX_POINTS)]
    return {"steps": steps, "evals": evals}


def summary(run_id: str, root: Path | None = None) -> dict[str, Any]:
    status = read_status(run_id, root)
    frozen = read_config(run_id, root)
    config = frozen["config"]
    experiment = (frozen.get("provenance") or {}).get("experiment") or {}
    result = read_result(run_id, root) or {}
    started, finished = status.get("started_at"), status.get("finished_at")
    seconds = result.get("seconds")
    if seconds is None and started:
        end = datetime.fromisoformat(finished) if finished else datetime.now(UTC)
        seconds = round((end - datetime.fromisoformat(started)).total_seconds(), 1)
    return {
        "id": run_id,
        "name": config["name"],
        "base_model": config["base_model"],
        "dataset_id": config["dataset_id"],
        "method": config["method"],
        "trainer": config["trainer"],
        "mode": config.get("mode", "train"),
        "experiment_id": experiment.get("id"),
        "variant": experiment.get("label"),
        "state": status["state"],
        "phase": status.get("phase"),
        "step": status.get("step", 0),
        "total_steps": status.get("total_steps", 0),
        "epoch": status.get("epoch", 0.0),
        "created_at": status.get("created_at"),
        "finished_at": finished,
        "seconds": seconds,
        "best": status.get("best"),
        "result_model_id": status.get("result_model_id"),
        "error": status.get("error"),
    }


def list_runs(root: Path | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(training_dir(root).iterdir(), reverse=True):
        if path.is_dir() and RUN_ID_RE.match(path.name):
            try:
                out.append(summary(path.name, root))
            except (FileNotFoundError, KeyError, ValueError):
                continue
    return out


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid < 2:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def active_run(root: Path | None = None) -> dict[str, Any] | None:
    """The training run using the GPU right now, from any process. None when idle."""
    for item in list_runs(root):
        if item["state"] in ACTIVE_STATES:
            return item
    return None


def training_busy(root: Path | None = None) -> str | None:
    """Reason serving and scoring must wait, or None. Used by the model server and the pipeline."""
    run = active_run(root)
    if run is None:
        return None
    return f"a training run ({run['name']}, {run['id']}) is using the GPU"


def disk_mb(run_id: str, root: Path | None = None) -> float:
    path = run_path(run_id, root)
    return round(sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / 1e6, 1)


def clean_checkpoints(run_id: str, root: Path | None = None, *, preview: bool = False) -> dict[str, Any]:
    """Remove every checkpoint except the best one. Returns ``{"freed_mb", "removed": [names]}``; ``preview`` only measures."""
    status = read_status(run_id, root)
    if status["state"] in ACTIVE_STATES:
        raise ValueError("stop the training run before cleaning its checkpoints")
    folder = run_path(run_id, root) / "checkpoints"
    result = read_result(run_id, root) or {}
    best_step = (status.get("best") or {}).get("step")
    keep = {"best"} | {
        c["name"]
        for c in result.get("checkpoints") or []
        if best_step is not None and c.get("step") == best_step
    }
    removed, freed = [], 0
    for item in sorted(folder.iterdir()) if folder.is_dir() else []:
        if item.name in keep:
            continue
        freed += (
            sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
            if item.is_dir()
            else item.stat().st_size
        )
        removed.append(item.name)
        if not preview:
            shutil.rmtree(item) if item.is_dir() else item.unlink()
    if removed and not preview and result:
        result["checkpoints"] = [c for c in result.get("checkpoints") or [] if c.get("name") not in removed]
        write_json(run_path(run_id, root) / "result.json", result)
    return {"freed_mb": round(freed / 1e6, 1), "removed": removed}


def delete_preview(run_id: str, root: Path | None = None) -> list[str]:
    path = assert_under(run_path(run_id, root), training_dir(root))
    return [str(path)] if path.exists() else []


def delete(run_id: str, root: Path | None = None) -> list[str]:
    """Remove the run folder. Refuses while the run is active. The registered model, if any, is not touched."""
    status = read_status(run_id, root)
    if status["state"] in ACTIVE_STATES:
        raise ValueError("stop the training run before deleting it")
    paths = delete_preview(run_id, root)
    for item in paths:
        shutil.rmtree(item)
    return paths
