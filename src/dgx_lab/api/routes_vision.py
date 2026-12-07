"""Vision-to-decision compound experiment API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from dgx_lab.api.common import _mutate_error
from dgx_lab.jobs import JobBusy, cancel_job, submit
from dgx_lab.paths import data_root
from dgx_lab.vision import get_compound, list_compounds, run_vision_smoke, smoke_status, start_compound

router = APIRouter()


class CompoundBody(BaseModel):
    name: str = "Vision state experiment"
    source: dict[str, Any]
    vision_model_id: str
    vision_prompt: str | None = None
    downstream_prompt: str | None = None
    state_schema: dict[str, Any] | None = None
    tasks: list[str]
    models: list[str]
    eval_split: str = "gold"
    limit: int | None = None
    seed: int = 1
    library_id: str | None = None
    judge_model: str | None = None


class SmokeBody(BaseModel):
    model_id: str
    image_path: str


@router.post("/vision/smoke")
def vision_smoke(body: SmokeBody) -> dict[str, Any]:
    try:
        return submit(
            "vision-smoke",
            "pipeline",
            lambda job: run_vision_smoke(job, body.model_id, body.image_path),
            params=body.model_dump(),
            root=data_root(),
        )
    except (KeyError, ValueError, PermissionError, JobBusy) as exc:
        raise _mutate_error(exc) from exc


@router.get("/vision/smoke/{model_id}")
def vision_smoke_status(model_id: str) -> dict[str, Any]:
    try:
        return smoke_status(model_id)
    except KeyError as exc:
        raise _mutate_error(exc) from exc


@router.post("/vision/experiments")
def vision_experiment_start(body: CompoundBody) -> dict[str, Any]:
    try:
        return start_compound(body.model_dump())
    except (KeyError, ValueError, PermissionError, RuntimeError, JobBusy) as exc:
        raise _mutate_error(exc) from exc


@router.get("/vision/experiments")
def vision_experiments_list() -> list[dict[str, Any]]:
    return list_compounds()


@router.get("/vision/experiments/{experiment_id}")
def vision_experiment_get(experiment_id: str) -> dict[str, Any]:
    try:
        return get_compound(experiment_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/vision/experiments/{experiment_id}/cancel")
def vision_experiment_cancel(experiment_id: str) -> dict[str, Any]:
    try:
        get_compound(experiment_id)
        return cancel_job(str(experiment_id))
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
