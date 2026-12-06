"""Training: options, preflight, runs (start, watch, stop, resume, rerun, delete), the base-vs-tuned verdict and per-class report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dgx_lab.api.common import _mutate_error
from dgx_lab.catalog import dataset_by_id, list_datasets, list_models, model_by_id
from dgx_lab.gpu_coordination import laya_match_active, release_gpu_transition, reserve_gpu_transition
from dgx_lab.jobs import Job, JobBusy, get_job, submit
from dgx_lab.matrix import parse_row_limit
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.report import _metrics, comparable_groups
from dgx_lab.significance import compare_significance
from dgx_lab.sweeps import run_sweep
from dgx_lab.tracking import load_cases, run_dir
from dgx_lab.training import preflight as pf
from dgx_lab.training import register, runner, store
from dgx_lab.training.classes import CLASS_TASKS, compare_classes
from dgx_lab.training.config import (
    DEFAULTS,
    FULL_FINE_TUNE_MAX_B,
    LIMITS,
    PRESETS,
    TRAINER_TASKS,
    settings_label,
    trainer_for,
)
from dgx_lab.training.register import CARD_ENGINES

router = APIRouter()
SIGNIFICANT_P = 0.05


class StartBody(BaseModel):
    config: dict[str, Any]
    stop_server: bool = False


class ResumeBody(BaseModel):
    stop_server: bool = False


class EvaluateBody(BaseModel):
    split: str = "test"
    rows: int | None = Field(default=None, ge=1)


def _lab() -> Path:
    return ensure_data_layout(data_root())


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=f"Unknown model or dataset: {exc.args[0]}")
    return _mutate_error(exc)


def _state_error(exc: Exception) -> HTTPException:
    """A run that is in the wrong state for the request is a conflict, not a bad request."""
    return (
        HTTPException(status_code=409, detail=str(exc)) if isinstance(exc, ValueError) else _mutate_error(exc)
    )


def _status(run_id: str, lab: Path) -> dict[str, Any]:
    """The run's status; raises 400 for a malformed id and 404 for an unknown run."""
    try:
        return store.read_status(run_id, lab)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


def _config(run_id: str, lab: Path) -> dict[str, Any]:
    _status(run_id, lab)
    return store.read_config(run_id, lab)["config"]


def _guard_gpu(lab: Path, stop_server: bool) -> None:
    if laya_match_active():
        raise HTTPException(
            status_code=409, detail="A Laya Arena match is using the GPU; wait for it to finish"
        )
    gpu = pf.gpu_state(lab)
    if gpu["training"]:
        raise HTTPException(
            status_code=409, detail=f"training run {gpu['training']} is already using the GPU"
        )
    if gpu["scoring"]:
        raise HTTPException(status_code=409, detail="a score is running; wait for it or stop it")
    if gpu["serving"] and not stop_server:
        raise HTTPException(
            status_code=409,
            detail=f"{gpu['serving']} is being served and holds the GPU; stop it on Models, or start with stop_server",
        )


def _start(raw: dict[str, Any], stop_server: bool, lab: Path) -> dict[str, Any]:
    _guard_gpu(lab, stop_server)
    name = str(raw.get("name") or "")
    if raw.get("trainer") != "stub" and pf.name_taken(name, lab):
        raise HTTPException(status_code=409, detail=f"a model named {name} already exists; pick another name")
    try:
        model = model_by_id(str(raw.get("base_model") or ""), lab_root=lab)
        reserve_gpu_transition("training start")
        try:
            return runner.start(pf.resolve_raw(raw, model), stop_server=stop_server, root=lab)
        finally:
            release_gpu_transition("training start")
    except (FileNotFoundError, KeyError, ValueError, JobBusy) as exc:
        raise _error(exc) from exc


def _model_option(model: dict[str, Any]) -> dict[str, Any]:
    engine = model["engine"]
    trainer, methods, blocker = None, [], None
    if engine not in CARD_ENGINES:
        blocker = f"{model['name']} ({engine}) cannot be trained here."
    else:
        trainer = trainer_for(engine)
        methods = (
            ["full"]
            if trainer == "laya"
            else ["lora"] + (["full"] if (model.get("params_b") or 0) <= FULL_FINE_TUNE_MAX_B else [])
        )
        if not model["installed"]:
            blocker = f"{model['name']} has no weights on disk. Download it on Models."
    return {
        "id": model["id"],
        "name": model["name"],
        "engine": engine,
        "trainer": trainer,
        "methods": methods,
        "params_b": model.get("params_b"),
        "installed": model["installed"],
        "blocker": blocker,
    }


@router.get("/training/options")
def training_options() -> dict[str, Any]:
    lab = _lab()
    return {
        "models": [_model_option(model) for model in list_models(lab_root=lab) if model.get("attachable")],
        "datasets": [
            {
                "id": item["id"],
                "name": item["name"],
                "task": item["task"],
                "train_rows": item["splits"]["train"],
                "trainers": [trainer for trainer, tasks in TRAINER_TASKS.items() if item["task"] in tasks],
            }
            for item in list_datasets(lab_root=lab, materialize=False)
        ],
        "presets": [{key: preset[key] for key in ("id", "name", "description")} for preset in PRESETS],
        "defaults": DEFAULTS,
        "limits": LIMITS,
        "packages": pf.package_status(),
        "gpu": pf.gpu_state(lab),
    }


@router.post("/training/preflight")
def training_preflight(body: dict[str, Any]) -> dict[str, Any]:
    return pf.preflight(body)


@router.post("/training/runs")
def run_start(body: StartBody) -> dict[str, Any]:
    return _start(body.config, body.stop_server, _lab())


@router.get("/training/runs")
def runs_list() -> list[dict[str, Any]]:
    return store.list_runs(_lab())


@router.get("/training/runs/{run_id}")
def run_get(run_id: str) -> dict[str, Any]:
    lab = _lab()
    status = _status(run_id, lab)
    saved = store.read_config(run_id, lab)
    result = store.read_result(run_id, lab)
    report = store.run_path(run_id, lab) / "data_report.json"
    return {
        "summary": store.summary(run_id, lab),
        "config": saved["config"],
        "provenance": saved.get("provenance") or {},
        "status": status,
        "result": result,
        "repro_command": runner.repro_command(run_id),
        "settings_label": settings_label(saved["config"]),
        "data_report": json.loads(report.read_text(encoding="utf-8")) if report.exists() else None,
        "disk_mb": store.disk_mb(run_id, lab),
        "lr_find": (result or {}).get("lr_find"),
    }


@router.get("/training/runs/{run_id}/metrics")
def run_metrics(run_id: str) -> dict[str, Any]:
    lab = _lab()
    _status(run_id, lab)
    return store.read_metrics(run_id, lab)


@router.post("/training/runs/{run_id}/cancel")
def run_cancel(run_id: str) -> dict[str, Any]:
    lab = _lab()
    job_id = _status(run_id, lab).get("job_id")
    try:
        summary = runner.cancel(run_id, lab)
    except (FileNotFoundError, ValueError) as exc:
        raise _state_error(exc) from exc
    return {"run": summary, "job": get_job(job_id, lab) if job_id else None}


@router.post("/training/runs/{run_id}/resume")
def run_resume(run_id: str, body: ResumeBody | None = None) -> dict[str, Any]:
    lab = _lab()
    _status(run_id, lab)
    stop_server = bool(body and body.stop_server)
    try:
        _guard_gpu(lab, stop_server)
        reserve_gpu_transition("training start")
        try:
            return runner.resume(run_id, stop_server=stop_server, root=lab)
        finally:
            release_gpu_transition("training start")
    except (FileNotFoundError, ValueError, JobBusy) as exc:
        raise _state_error(exc) from exc


@router.post("/training/runs/{run_id}/rerun")
def run_rerun(run_id: str) -> dict[str, Any]:
    lab = _lab()
    _status(run_id, lab)
    return _start(pf.rerun_config(run_id, lab), False, lab)


@router.delete("/training/runs/{run_id}")
def run_delete(run_id: str, preview: bool = False, with_model: bool = False) -> dict[str, Any]:
    """Remove the run folder; with ``with_model`` also the model card, weights and adapter this run registered."""
    lab = _lab()
    status = _status(run_id, lab)
    try:
        model = register.made_model(run_id, lab)
        if preview:
            paths = store.delete_preview(run_id, lab) + (model["paths"] if with_model and model else [])
            return {"deleted": False, "paths": paths, "model": model}
        if status["state"] in store.ACTIVE_STATES:
            raise ValueError("stop the training run before deleting it")
        removed = register.delete_made_model(model, lab) if with_model and model else []
        return {"deleted": True, "paths": store.delete(run_id, lab) + removed, "model": model}
    except (FileNotFoundError, ValueError) as exc:
        raise _state_error(exc) from exc


@router.post("/training/runs/{run_id}/evaluate")
def run_evaluate(run_id: str, body: EvaluateBody) -> dict[str, Any]:
    lab = _lab()
    if laya_match_active():
        raise HTTPException(
            status_code=409, detail="A Laya Arena match is using the GPU; wait for it to finish"
        )
    config = _config(run_id, lab)
    if body.split not in {"test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be test or gold")
    try:
        model_by_id(config["name"], lab_root=lab)
    except KeyError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"{config['name']} is not registered as a model yet; wait for the run to finish",
        ) from exc
    models, datasets = [config["base_model"], config["name"]], [config["dataset_id"]]

    def work(job: Job) -> dict[str, Any]:
        return run_sweep(
            job,
            models=models,
            datasets=datasets,
            split=body.split,
            limit=body.rows,
            skip_existing=True,
            root=lab,
        )

    try:
        job = submit(
            "sweep",
            "pipeline",
            work,
            params={
                "models": models,
                "datasets": datasets,
                "split": body.split,
                "limit": body.rows,
                "training_run": run_id,
            },
            root=lab,
        )
    except JobBusy as exc:
        raise _mutate_error(exc) from exc
    return {"job": job}


def _newest_scored(metas: list[dict[str, Any]], model_id: str, lab: Path) -> dict[str, Any] | None:
    """``{run_id, model_id, value, primary, n, created_at}`` for the newest scored run of ``model_id``."""
    scored = []
    for meta in metas:
        metrics = _metrics(run_dir(str(meta["run_id"]), lab))
        if (
            meta.get("model_id") == model_id
            and meta.get("runner") not in {"oracle", "baseline"}
            and metrics
            and metrics.get("primary_value") is not None
        ):
            scored.append(
                {
                    "run_id": meta["run_id"],
                    "model_id": model_id,
                    "value": float(metrics["primary_value"]),
                    "primary": metrics.get("primary"),
                    "n": metrics.get("n"),
                    "created_at": str(meta.get("created_at") or ""),
                }
            )
    return max(scored, key=lambda item: (item["created_at"], item["run_id"])) if scored else None


def _verdict_text(split: str, delta: float, p_value: float | None, significant: bool, n: int | None) -> str:
    points = f"{delta * 100:+.1f}"
    detail = ", ".join(
        part
        for part in (
            None if p_value is None else ("p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"),
            None if not n else f"{n:,} rows",
        )
        if part
    )
    tail = f" ({detail})" if detail else ""
    if significant and delta > 0:
        return f"Tuned beats base by {points} points on {split}{tail}"
    if significant:
        return f"Tuned is worse than base by {abs(delta) * 100:.1f} points on {split}{tail}"
    return f"No clear difference: tuned is {points} points from base on {split}{tail}"


def _scored_pair(config: dict[str, Any], split: str, rows: str | None, lab: Path) -> dict[str, Any]:
    """``{best: (base, tuned) | None, seen: {base, tuned}, reason}``: the newest base and tuned scores on the same rows."""
    if split not in {"test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be test or gold")
    try:
        active, limit = parse_row_limit(rows)
    except ValueError as exc:
        raise _mutate_error(exc) from exc
    base_id, tuned_id = config["base_model"], config["name"]
    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    seen: dict[str, dict[str, Any] | None] = {"base": None, "tuned": None}
    for (_, _, _, group_limit), metas in comparable_groups(split, config["dataset_id"], lab).items():
        if active and group_limit != limit:
            continue
        base, tuned = _newest_scored(metas, base_id, lab), _newest_scored(metas, tuned_id, lab)
        seen = {"base": seen["base"] or base, "tuned": seen["tuned"] or tuned}
        if base and tuned and (best is None or tuned["created_at"] > best[1]["created_at"]):
            best = (base, tuned)
    reason = None
    if best is None:
        missing = [name for name, found in (("base", seen["base"]), ("tuned", seen["tuned"])) if not found]
        reason = (
            f"Score the {' and '.join(missing)} model on {split} first"
            if missing
            else f"Base and tuned were scored on {split} with different rows; score both with the same Rows choice"
        )
    return {"best": best, "seen": seen, "reason": reason}


@router.get("/training/runs/{run_id}/verdict")
def run_verdict(run_id: str, split: str = "test", rows: str | None = None) -> dict[str, Any]:
    lab = _lab()
    pair = _scored_pair(_config(run_id, lab), split, rows, lab)
    seen = pair["seen"]
    empty = {
        "ready": False,
        "base": seen["base"],
        "tuned": seen["tuned"],
        "metric": None,
        "delta": None,
        "significant": None,
        "p_value": None,
    }
    if pair["best"] is None:
        return {**empty, "reason": pair["reason"], "text": pair["reason"]}
    base, tuned = pair["best"]
    significance = compare_significance(tuned["run_id"], base["run_id"], lab)
    delta = tuned["value"] - base["value"]
    p_value = significance.get("p_value")
    significant = p_value is not None and p_value < SIGNIFICANT_P
    n = tuned["n"] or significance.get("n_paired")
    return {
        "ready": True,
        "base": base,
        "tuned": tuned,
        "metric": tuned["primary"],
        "delta": delta,
        "significant": significant,
        "p_value": p_value,
        "text": _verdict_text(split, delta, p_value, significant, n),
    }


@router.get("/training/runs/{run_id}/classes")
def run_classes(run_id: str, split: str = "test", rows: str | None = None) -> dict[str, Any]:
    """Per-label scores of tuned and base, from the same two scored runs the verdict uses. ``labels`` is False for a task without labels."""
    lab = _lab()
    config = _config(run_id, lab)
    try:
        task = dataset_by_id(config["dataset_id"], lab_root=lab, materialize=False)["task"]
    except KeyError:
        return {
            "ready": False,
            "labels": False,
            "reason": f"The dataset {config['dataset_id']} is no longer in the lab",
        }
    if task not in CLASS_TASKS:
        return {
            "ready": False,
            "labels": False,
            "reason": f"A per-class report needs a labelling task (categorize or route); this dataset is {task}",
        }
    pair = _scored_pair(config, split, rows, lab)
    if pair["best"] is None:
        return {"ready": False, "labels": True, "reason": pair["reason"]}
    base, tuned = pair["best"]
    base_cases, tuned_cases = (
        load_cases(run_dir(base["run_id"], lab)),
        load_cases(run_dir(tuned["run_id"], lab)),
    )
    if not base_cases or not tuned_cases:
        return {
            "ready": False,
            "labels": True,
            "reason": f"The scored rows were not saved; evaluate again on {split}",
        }
    report = compare_classes(tuned_cases, base_cases)
    report["tuned"].update(run_id=tuned["run_id"], model_id=tuned["model_id"])
    report["base"].update(run_id=base["run_id"], model_id=base["model_id"])
    return {"ready": True, "labels": True, "split": split, **report}
