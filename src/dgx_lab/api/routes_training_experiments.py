"""Training experiments, presets, run comparison, checkpoint cleanup and the learning-rate range test."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from dgx_lab.api.common import _mutate_error
from dgx_lab.api.routes_training import _error, _guard_gpu, _lab, _start, _state_error, _status
from dgx_lab.gpu_coordination import release_gpu_transition, reserve_gpu_transition
from dgx_lab.jobs import JobBusy
from dgx_lab.training import compare as compare_mod
from dgx_lab.training import experiment, presets, store
from dgx_lab.training import preflight as pf

router = APIRouter()
LR_FIND_SUFFIX = "-lrfind"


class ExperimentBody(BaseModel):
    name: str
    config: dict[str, Any]
    variants: list[dict[str, Any]] | None = None
    grid: dict[str, list[Any]] | None = None
    seeds: list[int] | None = None
    learning_curve: dict[str, Any] | None = None
    stop_server: bool = False


class PresetBody(BaseModel):
    name: str
    description: str = ""
    config: dict[str, Any]


class CleanBody(BaseModel):
    preview: bool = False


@router.post("/training/experiments")
def experiment_start(body: ExperimentBody) -> dict[str, Any]:
    lab = _lab()
    _guard_gpu(lab, body.stop_server)
    try:
        reserve_gpu_transition("training experiment start")
        try:
            return experiment.start(
                body.model_dump(exclude={"stop_server"}), lab, stop_server=body.stop_server
            )
        finally:
            release_gpu_transition("training experiment start")
    except (KeyError, ValueError, JobBusy) as exc:
        raise _error(exc) from exc


@router.get("/training/experiments")
def experiments_list() -> list[dict[str, Any]]:
    return experiment.list_experiments(_lab())


@router.get("/training/experiments/{exp_id}")
def experiment_get(exp_id: str) -> dict[str, Any]:
    try:
        return experiment.read(exp_id, _lab())
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.get("/training/experiments/{exp_id}/curve")
def experiment_curve(exp_id: str) -> dict[str, Any]:
    try:
        return experiment.curve(exp_id, _lab())
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/training/experiments/{exp_id}/cancel")
def experiment_cancel(exp_id: str) -> dict[str, Any]:
    lab = _lab()
    try:
        experiment.read(exp_id, lab)
        return experiment.cancel(exp_id, lab)
    except FileNotFoundError as exc:
        raise _mutate_error(exc) from exc
    except ValueError as exc:
        raise _state_error(exc) from exc


@router.get("/training/presets")
def presets_list() -> list[dict[str, Any]]:
    return presets.list_presets(_lab())


@router.post("/training/presets")
def preset_create(body: PresetBody) -> dict[str, Any]:
    try:
        return presets.create(body.name, body.description, body.config, _lab())
    except ValueError as exc:
        raise _mutate_error(exc) from exc


@router.get("/training/presets/{preset_id}")
def preset_get(preset_id: str) -> dict[str, Any]:
    try:
        return presets.get(preset_id, _lab())
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.delete("/training/presets/{preset_id}")
def preset_delete(preset_id: str) -> dict[str, Any]:
    try:
        return presets.delete(preset_id, _lab())
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.get("/training/compare")
def runs_compare(ids: str = "") -> dict[str, Any]:
    try:
        return compare_mod.compare([item.strip() for item in ids.split(",") if item.strip()], _lab())
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/training/runs/{run_id}/clean")
def run_clean(run_id: str, body: CleanBody | None = None) -> dict[str, Any]:
    lab = _lab()
    _status(run_id, lab)
    try:
        return store.clean_checkpoints(run_id, lab, preview=bool(body and body.preview))
    except (FileNotFoundError, ValueError) as exc:
        raise _state_error(exc) from exc


@router.post("/training/lr-find")
def lr_find(body: dict[str, Any]) -> dict[str, Any]:
    raw = {key: value for key, value in body.items() if key != "stop_server"}
    name = str(raw.get("name") or "").strip()
    lab = _lab()
    base = f"{name[: 64 - len(LR_FIND_SUFFIX)]}{LR_FIND_SUFFIX}"
    raw = {
        **raw,
        "mode": "lr_find",
        "hyper": {**(raw.get("hyper") or {}), "scheduler": "lr_range"},
        "name": base if base not in pf._taken_names(lab) else pf.next_name(base, lab),
    }
    return _start(raw, bool(body.get("stop_server")), lab)
