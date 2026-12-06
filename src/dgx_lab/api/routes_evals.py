"""Eval suite API: kinds, suites, and re-judging a saved run."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from dgx_lab.api.common import _mutate_error
from dgx_lab.eval_suites import get_suite, list_kinds, list_suites, plan_suite, start_rejudge, start_suite
from dgx_lab.jobs import JobBusy, cancel_job

router = APIRouter()


class SuiteBody(BaseModel):
    name: str | None = None
    kind: str
    dataset_ids: list[str]
    models: list[str]
    judge_model: str | None = None
    eval_split: str = "gold"
    limit: int | None = None
    library_id: str | None = None


class RejudgeBody(BaseModel):
    judge_model: str


@router.get("/evals/kinds")
def evals_kinds() -> list[dict[str, Any]]:
    return list_kinds()


@router.post("/evals/suites/plan")
def evals_suite_plan(body: SuiteBody) -> dict[str, Any]:
    """Validation, warnings and the work estimate, without starting anything."""
    try:
        return plan_suite(body.model_dump())
    except (KeyError, ValueError, FileNotFoundError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/evals/suites")
def evals_suite_start(body: SuiteBody) -> dict[str, Any]:
    try:
        return start_suite(body.model_dump())
    except (KeyError, ValueError, FileNotFoundError, JobBusy) as exc:
        raise _mutate_error(exc) from exc


@router.get("/evals/suites")
def evals_suites() -> list[dict[str, Any]]:
    return list_suites()


@router.get("/evals/suites/{suite_id}")
def evals_suite_get(suite_id: str) -> dict[str, Any]:
    try:
        return get_suite(suite_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/evals/suites/{suite_id}/cancel")
def evals_suite_cancel(suite_id: str) -> dict[str, Any]:
    try:
        get_suite(suite_id)
        return cancel_job(suite_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/runs/{run_id}/rejudge")
def run_rejudge(run_id: str, body: RejudgeBody) -> dict[str, Any]:
    try:
        return start_rejudge(run_id, body.judge_model)
    except (KeyError, ValueError, FileNotFoundError, JobBusy) as exc:
        raise _mutate_error(exc) from exc
