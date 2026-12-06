"""Arena routes: models, brief, rules, play settings, matches, series, replay, leaderboard."""

from __future__ import annotations

import os
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from dgx_lab.api.common import _mutate_error
from dgx_lab.arena import (
    SERIES_MAX,
    arena_brief,
    arena_leaderboard,
    arena_rules,
    iter_match_events,
    iter_series_events,
    list_arena_models,
    list_matches,
    play_settings,
    read_arena_logs,
    read_match_trace,
    require_arena_model,
    reset_arena_rules,
    save_arena_rules,
    update_play_settings,
)
from dgx_lab.paths import data_root, ensure_data_layout

router = APIRouter()

NDJSON = "application/x-ndjson"


def _token() -> str:
    return os.environ.get("DGX_LAB_API_TOKEN", "")


class MatchBody(BaseModel):
    model_id: str = "qwen3-8b"
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class SeriesBody(BaseModel):
    model_id: str
    count: int = Field(default=5, ge=1, le=SERIES_MAX)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1 - SERIES_MAX)


class RulesBody(BaseModel):
    rules: str


@router.get("/arenas/models")
def arenas_models() -> dict[str, Any]:
    return list_arena_models(token=_token())


@router.get("/arenas/brief")
def arenas_brief(model_id: str = "") -> dict[str, Any]:
    try:
        return arena_brief(model_id=model_id or None)
    except Exception as exc:
        raise _mutate_error(exc) from exc


@router.get("/arenas/rules")
def arenas_rules(model_id: str = "") -> dict[str, Any]:
    try:
        return arena_rules(model_id=model_id or None)
    except Exception as exc:
        raise _mutate_error(exc) from exc


@router.put("/arenas/rules")
def arenas_rules_save(body: RulesBody) -> dict[str, Any]:
    try:
        return save_arena_rules(body.rules)
    except Exception as exc:
        raise _mutate_error(exc) from exc


@router.delete("/arenas/rules")
def arenas_rules_reset() -> dict[str, Any]:
    return reset_arena_rules()


@router.get("/arenas/models/{model_id}/play")
def arenas_play_settings(model_id: str) -> dict[str, Any]:
    try:
        return play_settings(model_id)
    except Exception as exc:
        raise _mutate_error(exc) from exc


@router.put("/arenas/models/{model_id}/play")
def arenas_play_settings_save(model_id: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        return update_play_settings(model_id, body)
    except Exception as exc:
        raise _mutate_error(exc) from exc


@router.get("/arenas/logs")
def arenas_logs(limit: int = 30) -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    return {"logs": read_arena_logs(lab, limit=limit)}


@router.get("/arenas/matches")
def arenas_matches(limit: int = 100, model_id: str = "") -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    return {"matches": list_matches(lab, limit=limit, model_id=model_id or None)}


@router.get("/arenas/leaderboard")
def arenas_leaderboard() -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    return arena_leaderboard(lab)


@router.get("/arenas/matches/{match_id}")
def arenas_match_trace(match_id: str) -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    try:
        return read_match_trace(lab, match_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/arenas/match")
def arenas_match(body: MatchBody) -> StreamingResponse:
    try:
        require_arena_model(body.model_id, token=_token())
    except Exception as exc:
        raise _mutate_error(exc) from exc
    return StreamingResponse(
        iter_match_events(model_id=body.model_id, token=_token(), seed=body.seed),
        media_type=NDJSON,
    )


@router.post("/arenas/series")
def arenas_series(body: SeriesBody) -> StreamingResponse:
    try:
        require_arena_model(body.model_id, token=_token())
        events = iter_series_events(model_id=body.model_id, count=body.count, token=_token(), seed=body.seed)
    except Exception as exc:
        raise _mutate_error(exc) from exc
    return StreamingResponse(events, media_type=NDJSON)
