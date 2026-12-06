"""Background job status for builds, downloads, serve swaps, and sweeps."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from dgx_lab.jobs import cancel_job, get_job, list_jobs

router = APIRouter()


@router.get("/jobs")
def jobs(kind: str | None = None, limit: int = 50) -> dict[str, Any]:
    return {"jobs": list_jobs(kind=kind, limit=max(1, min(limit, 200)))}


@router.get("/jobs/{job_id}")
def job_detail(job_id: str) -> dict[str, Any]:
    try:
        return get_job(job_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> dict[str, Any]:
    try:
        return cancel_job(job_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
