"""Start, resume and stop training runs. A job thread owns a worker subprocess and mirrors its progress."""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from dgx_lab.audit import audit
from dgx_lab.catalog import dataset_by_id, model_by_id
from dgx_lab.checks import check_dataset
from dgx_lab.jobs import Job, JobBusy, JobCancelled, active_job, submit
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.tracking import write_json
from dgx_lab.training import store
from dgx_lab.training.config import TRAINER_TASKS, config_sha, stub_allowed, validate_config
from dgx_lab.training.store import read_config

PACKAGES = ("torch", "transformers", "peft", "accelerate", "laya")
STOP_GRACE_S = 180.0  # a stopped worker saves a checkpoint; give it time before killing it
POLL_S = 1.0
_REPO = Path(__file__).resolve().parents[3]


def worker_command(run_dir: Path, *, resume: bool = False) -> list[str]:
    """``uv run`` with the extras, like ``scripts/fit-laya``. Tests and the stub use the current interpreter."""
    tail = ["-m", "dgx_lab.training.worker", str(run_dir), *(["--resume"] if resume else [])]
    if stub_allowed() or os.environ.get("DGX_LAB_TRAIN_PYTHON") or shutil.which("uv") is None:
        return [os.environ.get("DGX_LAB_TRAIN_PYTHON") or sys.executable, *tail]
    return ["uv", "run", "--extra", "decision", "--extra", "train", "python", *tail]


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def provenance(config: dict[str, Any], model: dict[str, Any], lab: Path) -> dict[str, Any]:
    from dgx_lab.model_server import lab_provenance

    try:
        hashes = check_dataset(config["dataset_id"], lab).get("hashes") or {}
    except Exception:  # noqa: BLE001 - provenance never blocks a run
        hashes = {}
    return {
        "config_sha": config_sha(config),
        "dataset_sha256": hashes,
        "base_revision": model.get("revision"),
        "git_commit": lab_provenance(config["base_model"]).get("git_commit"),
        "packages": package_versions(),
        "created_by": "dgx_lab.training",
    }


def check_startable(
    config: dict[str, Any], model: dict[str, Any], dataset: dict[str, Any], lab: Path
) -> None:
    """Raise ValueError for anything that makes starting pointless. B's preflight reports these without raising."""
    from dgx_lab.pipeline import pipeline_progress

    trainer = config["trainer"]
    if trainer != "stub":
        if not model.get("installed"):
            raise ValueError(f"{model['name']} has no weights on disk; download it on Models")
        if dataset["task"] not in TRAINER_TASKS[trainer]:
            raise ValueError(f"{trainer} training does not support {dataset['task']} datasets")
    if pipeline_progress(lab)["active"]:
        raise ValueError("a score is running; wait for it or stop it")
    running = store.active_run(lab)
    if running:
        raise JobBusy(f"training run {running['name']} is already using the GPU")


def prepare(
    raw: dict[str, Any], *, stop_server: bool, lab: Path, experiment: dict[str, Any] | None = None
) -> str:
    """Validate and freeze a run (not started yet). Returns the run id. Raises ValueError, KeyError, JobBusy."""
    from dgx_lab.model_server import model_server_status

    model = model_by_id(str(raw.get("base_model") or ""), lab_root=lab)
    config = validate_config(raw, model)
    dataset = dataset_by_id(config["dataset_id"], lab_root=lab, materialize=False)
    check_startable(config, model, dataset, lab)
    serving = model_server_status()
    if serving.get("model_id") and not stop_server and not stub_allowed():
        raise ValueError(
            f"{serving['model_id']} is being served and holds the GPU; stop it on Models, or start with stop_server"
        )
    frozen = provenance(config, model, lab)
    if experiment:
        frozen = {**frozen, "experiment": experiment}
    return store.create(config, frozen, lab)


def start(raw: dict[str, Any], *, stop_server: bool = False, root: Path | None = None) -> dict[str, Any]:
    """Validate, freeze and start a run. Returns ``{"run": summary, "job": job}``. Raises ValueError, KeyError, JobBusy."""
    lab = ensure_data_layout(root or data_root())
    run_id = prepare(raw, stop_server=stop_server, lab=lab)
    return {
        "run": store.summary(run_id, lab),
        "job": _launch(run_id, lab, stop_server=stop_server, resume=False),
    }


def resume(run_id: str, *, stop_server: bool = False, root: Path | None = None) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    status = store.read_status(run_id, lab)
    if status["state"] not in {"cancelled", "interrupted", "failed"}:
        raise ValueError(f"a {status['state']} run cannot be resumed")
    if status.get("step", 0) < 1:
        raise ValueError("nothing was trained yet; start a new run instead")
    if read_config(run_id, lab)["config"].get("mode") == "lr_find":
        raise ValueError("a learning-rate test cannot be resumed; start it again")
    deadline = time.monotonic() + 15.0  # a run that was just stopped is still handing the GPU back
    while active_job(store.TRAIN_RESOURCE) and time.monotonic() < deadline:
        time.sleep(0.2)
    running = store.active_run(lab)
    if running:
        raise JobBusy(f"training run {running['name']} is already using the GPU")
    store.update_status(
        run_id, lab, state="queued", error=None, pid=None, created_at=status.get("created_at")
    )
    return {
        "run": store.summary(run_id, lab),
        "job": _launch(run_id, lab, stop_server=stop_server, resume=True),
    }


def _launch(run_id: str, lab: Path, *, stop_server: bool, resume: bool) -> dict[str, Any]:
    job = submit(
        "train",
        store.TRAIN_RESOURCE,
        lambda j: _supervise(j, run_id, lab, stop_server=stop_server, resume=resume),
        params={"run_id": run_id, "resume": resume},
        root=lab,
    )
    store.update_status(run_id, lab, job_id=job["id"])
    audit("train.resume" if resume else "train.start", lab_root=lab, run_id=run_id, job_id=job["id"])
    return job


def _supervise(job: Job, run_id: str, lab: Path, *, stop_server: bool, resume: bool) -> dict[str, Any]:
    summary = supervise_run(job, run_id, lab, stop_server=stop_server, resume=resume)
    auto_evaluate(run_id, lab, job)
    return summary


def supervise_run(job: Job, run_id: str, lab: Path, *, stop_server: bool, resume: bool) -> dict[str, Any]:
    """Run one worker to its end inside ``job``'s thread (an experiment calls this once per variant)."""
    from dgx_lab.model_server import model_server_status, stop_serving

    if stop_server and model_server_status().get("model_id") and not stub_allowed():
        job.log("Stopping the model server to free the GPU")
        stop_serving(job)
    run_dir = store.run_path(run_id, lab)
    log = (run_dir / "train.log").open("a", encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        worker_command(run_dir, resume=resume), cwd=_REPO, stdout=log, stderr=subprocess.STDOUT, env=env
    )
    stopped_at: float | None = None
    try:
        while True:
            try:
                proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                pass
            status = store.read_status(run_id, lab)
            job.progress(
                int(status.get("step") or 0),
                int(status.get("total_steps") or 0),
                str(status.get("phase") or ""),
            )
            if job.cancelled and stopped_at is None:
                stopped_at = time.monotonic()
                proc.send_signal(signal.SIGTERM)  # the worker checkpoints, then exits as "cancelled"
            if stopped_at is not None and time.monotonic() - stopped_at > STOP_GRACE_S:
                proc.kill()
    finally:
        log.close()
        if proc.poll() is None:
            proc.kill()
    status = store.read_status(run_id, lab)
    if status["state"] == "cancelled" or stopped_at is not None:
        raise JobCancelled(f"training run {run_id} stopped")
    if proc.returncode != 0:
        tail = (run_dir / "train.log").read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        for line in tail:
            job.log(line)
        if status["state"] in {"queued", "running"}:  # the worker died before it could say so
            store.update_status(
                run_id,
                lab,
                state="failed",
                finished_at=store.now(),
                error=f"worker exited with code {proc.returncode}",
            )
        raise RuntimeError(status.get("error") or f"worker exited with code {proc.returncode}")
    return store.summary(run_id, lab)


def cancel(run_id: str, root: Path | None = None) -> dict[str, Any]:
    from dgx_lab.jobs import cancel_job

    lab = ensure_data_layout(root or data_root())
    status = store.read_status(run_id, lab)
    if status["state"] not in store.ACTIVE_STATES:
        raise ValueError(f"the run is already {status['state']}")
    if status.get("job_id"):
        cancel_job(status["job_id"], lab)
    audit("train.cancel", lab_root=lab, run_id=run_id)
    return store.summary(run_id, lab)


def auto_evaluate(run_id: str, lab: Path, job: Job | None = None) -> str | None:
    """When the config asks (``after.evaluate``), start the base-vs-tuned Batch. Never fails the run; says why in its notes."""
    config = store.read_config(run_id, lab)["config"]
    split = (config.get("after") or {}).get("evaluate")
    if not split or store.read_status(run_id, lab)["state"] != "succeeded":
        return None
    job_id, problem = None, None
    try:
        from fastapi import HTTPException

        from dgx_lab.api import routes_training

        job_id = routes_training.run_evaluate(run_id, routes_training.EvaluateBody(split=split))["job"]["id"]
    except HTTPException as exc:
        problem = str(exc.detail)
    except Exception as exc:  # noqa: BLE001 - evaluating is a bonus; the trained model stands either way
        problem = f"{type(exc).__name__}: {exc}"
    result = store.read_result(run_id, lab) or {}
    result["after"] = {"evaluate_job_id": job_id}
    if problem:
        result["notes"] = [
            *(result.get("notes") or []),
            f"Automatic evaluation on {split} did not start: {problem}",
        ]
        if job:
            job.log(f"Automatic evaluation did not start: {problem}")
    write_json(store.run_path(run_id, lab) / "result.json", result)
    return job_id


def repro_command(run_id: str) -> str:
    """The CLI line that starts the same run again."""
    return f"dgxlab train start --run {run_id}"
