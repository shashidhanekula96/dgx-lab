"""Shared request bodies and error mapping for the API routers."""

from __future__ import annotations

from fastapi import HTTPException
from pydantic import BaseModel, Field

from dgx_lab.catalog import CatalogLockedError
from dgx_lab.corpus import assert_dataset_id
from dgx_lab.jobs import JobBusy


class GenerationBody(BaseModel):
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0, le=1)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    thinking: bool | None = None
    concurrency: int | None = Field(default=None, ge=1, le=64)


def _mutate_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (CatalogLockedError, JobBusy)):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def _dataset_or_404(dataset_id: str) -> str:
    try:
        return assert_dataset_id(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
