"""Playground: try one row or free text on the served model with any settings."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from dgx_lab.api.common import GenerationBody, _mutate_error
from dgx_lab.pipeline import PipelineBusy
from dgx_lab.playground import try_playground

router = APIRouter()


class PlaygroundBody(BaseModel):
    model_id: str
    dataset_id: str | None = None
    split: str = "gold"
    index: int = Field(default=0, ge=0)
    user: str | None = Field(default=None, max_length=32000)
    system_prompt: str | None = Field(default=None, max_length=8000)
    prompt_id: str | None = None
    generation: GenerationBody | None = None


@router.post("/playground")
def playground(body: PlaygroundBody) -> dict[str, Any]:
    generation = body.generation.model_dump(exclude_none=True) if body.generation else None
    try:
        return try_playground(
            model_id=body.model_id,
            dataset_id=body.dataset_id,
            split=body.split,
            index=body.index,
            user=body.user,
            system_prompt=body.system_prompt,
            prompt_id=body.prompt_id,
            generation=generation,
        )
    except PipelineBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown model or dataset: {exc}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"the model server failed: {exc}") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc
