"""Pipeline scoring: spec, readiness, run and sweep jobs, progress, stop, prompt templates."""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dgx_lab.api.common import GenerationBody, _mutate_error
from dgx_lab.catalog import dataset_by_id, list_datasets, list_models, model_by_id
from dgx_lab.corpus import load_split
from dgx_lab.gpu_coordination import laya_match_active
from dgx_lab.jobs import Job, JobBusy, submit
from dgx_lab.libraries import list_libraries
from dgx_lab.pipeline import (
    RUNNERS,
    SPLITS,
    check_request,
    model_readiness,
    pipeline_progress,
    request_stop,
    run_pipeline,
    stop_on_cancel,
)
from dgx_lab.prompts import delete_prompt, get_prompt, list_prompts, render, save_prompt
from dgx_lab.sweeps import refuse_judge_sweep, run_sweep

router = APIRouter()


def _guard_laya_match() -> None:
    if laya_match_active():
        raise HTTPException(
            status_code=409, detail="A Laya Arena match is using the GPU; wait for it to finish"
        )


class PipelineBody(BaseModel):
    model_id: str
    dataset_id: str
    split: str = "gold"
    runner: str | None = None
    library_id: str | None = None
    served_model: str | None = None
    limit: int | None = None
    generation: GenerationBody | None = None
    system_prompt: str | None = None
    decision_adapter: str = "auto"
    prompt_id: str | None = None
    judge_model: str | None = None


class SweepCell(BaseModel):
    model_id: str
    dataset_id: str


class SweepBody(BaseModel):
    models: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    cells: list[SweepCell] | None = None
    split: str = "gold"
    limit: int | None = Field(default=None, ge=1)
    generation: GenerationBody | None = None
    prompt_id: str | None = None
    library_id: str | None = None
    judge_model: str | None = None
    skip_existing: bool = True


class PreviewBody(BaseModel):
    dataset_id: str
    split: str = "gold"


def _token() -> str:
    return os.environ.get("DGX_LAB_API_TOKEN", "")


@router.get("/pipeline/progress")
def pipeline_progress_endpoint() -> dict[str, Any]:
    return pipeline_progress()


@router.post("/pipeline/stop")
def pipeline_stop() -> dict[str, Any]:
    return request_stop()


@router.get("/pipeline/readiness")
def pipeline_readiness() -> dict[str, Any]:
    return model_readiness(token=_token())


@router.get("/pipeline")
def pipeline_spec() -> dict[str, Any]:
    sets = [d for d in list_datasets() if d["id"] != "lab-smoke"]
    return {
        "stages": ["prepare", "score", "kpi", "compare"],
        "runners": list(RUNNERS),
        "splits": ["gold", "test", "train"],
        "models": list_models(),
        "datasets": sets,
        "libraries": list_libraries(),
    }


@router.post("/pipeline/run")
def pipeline_run(body: PipelineBody) -> dict[str, Any]:
    _guard_laya_match()
    generation = body.generation.model_dump(exclude_none=True) if body.generation else None
    kwargs: dict[str, Any] = {
        "model_id": body.model_id,
        "dataset_id": body.dataset_id,
        "split": body.split,
        "runner": body.runner,
        "library_id": body.library_id,
        "generation": generation,
        "system_prompt": body.system_prompt,
        "decision_adapter": body.decision_adapter,
        "prompt_id": body.prompt_id,
    }
    try:
        if body.limit is not None and body.limit < 1:
            raise ValueError("limit must be a positive integer")
        check_request(**kwargs)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        detail = f"Unknown model or dataset: {exc}" if isinstance(exc, KeyError) else str(exc)
        raise HTTPException(status_code=400, detail=detail) from exc

    def work(job: Job) -> dict[str, Any]:
        with stop_on_cancel(job):
            return run_pipeline(
                **kwargs,
                limit=body.limit,
                token=_token(),
                served_model=body.served_model,
                judge_model=body.judge_model,
                on_progress=job.progress,
            )

    try:
        return submit("pipeline-run", "pipeline", work, params=body.model_dump(exclude_none=True))
    except JobBusy as exc:
        raise _mutate_error(exc) from exc


@router.post("/sweeps")
def sweep_start(body: SweepBody) -> dict[str, Any]:
    _guard_laya_match()
    cells = [(cell.model_id, cell.dataset_id) for cell in body.cells] if body.cells else None
    models = sorted({m for m, _ in cells}) if cells else body.models
    datasets = sorted({d for _, d in cells}) if cells else body.datasets
    try:
        if body.split not in SPLITS:
            raise ValueError("split must be train, test, or gold")
        if not models or not datasets:
            raise ValueError("pick at least one model and one dataset")
        for model_id in models:
            model_by_id(model_id)
        for dataset_id in datasets:
            dataset_by_id(dataset_id, materialize=False)
        if body.prompt_id:
            get_prompt(body.prompt_id)
        refuse_judge_sweep(body.library_id, datasets)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        detail = f"Unknown model or dataset: {exc}" if isinstance(exc, KeyError) else str(exc)
        raise HTTPException(status_code=400, detail=detail) from exc
    generation = body.generation.model_dump(exclude_none=True) if body.generation else None

    def work(job: Job) -> dict[str, Any]:
        return run_sweep(
            job,
            models=body.models,
            datasets=body.datasets,
            split=body.split,
            limit=body.limit,
            generation=generation or None,
            prompt_id=body.prompt_id,
            library_id=body.library_id,
            judge_model=body.judge_model,
            skip_existing=body.skip_existing,
            cells=cells,
        )

    try:
        return submit("sweep", "pipeline", work, params=body.model_dump(exclude_none=True))
    except JobBusy as exc:
        raise _mutate_error(exc) from exc


@router.get("/prompts")
def prompts_list(task: str | None = None) -> dict[str, Any]:
    return {"prompts": list_prompts(task)}


@router.get("/prompts/{prompt_id}")
def prompts_get(prompt_id: str) -> dict[str, Any]:
    try:
        return get_prompt(prompt_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/prompts")
def prompts_create(body: dict[str, Any]) -> dict[str, Any]:
    try:
        return save_prompt(body, overwrite=False)
    except ValueError as exc:
        raise _mutate_error(exc) from exc


@router.put("/prompts/{prompt_id}")
def prompts_update(prompt_id: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        get_prompt(prompt_id)
        return save_prompt({**body, "id": prompt_id})
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.delete("/prompts/{prompt_id}")
def prompts_delete(prompt_id: str) -> dict[str, Any]:
    users = [m["name"] for m in list_models() if (m.get("defaults") or {}).get("prompt_id") == prompt_id]
    if users:
        raise HTTPException(
            status_code=409,
            detail=f"{prompt_id} is the default template for {', '.join(users)}. Change that first.",
        )
    try:
        return delete_prompt(prompt_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/prompts/{prompt_id}/preview")
def prompts_preview(prompt_id: str, body: PreviewBody) -> dict[str, Any]:
    try:
        card = get_prompt(prompt_id)
        task = str(dataset_by_id(body.dataset_id, materialize=False).get("task") or "")
        if card["task"] != task:
            raise ValueError(
                f"prompt {prompt_id} is for task {card['task']}, but {body.dataset_id} is {task}"
            )
        rows = load_split(body.dataset_id, body.split)[:3]
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc
    return {
        "prompt": card,
        "rows": [
            {"id": row.get("id"), "reference": row.get("reference"), "messages": render(card, row)}
            for row in rows
        ],
    }
