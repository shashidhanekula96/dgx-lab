"""Training data: find issues in the rows a run would learn from, and preview the fixes. See docs/reference/schemas.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from dgx_lab.api.common import _mutate_error
from dgx_lab.catalog import model_by_id
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.training.config import validate_config
from dgx_lab.training.data import build_training_rows
from dgx_lab.training.preflight import resolve_raw
from dgx_lab.training.recipe import find_issues

router = APIRouter()


class PreviewBody(BaseModel):
    config: dict[str, Any]


def _validated(raw: dict[str, Any], lab: Path) -> dict[str, Any]:
    """A raw config (optionally with ``preset``) validated against its base model's card."""
    base = str(raw.get("base_model") or "")
    model = model_by_id(base, lab_root=lab) if base and raw.get("trainer") != "stub" else None
    return validate_config(resolve_raw(raw, model), model)


@router.post("/training/data/issues")
def data_issues(body: dict[str, Any]) -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    try:
        return find_issues(_validated(body, lab), lab)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/training/data/preview")
def data_preview(body: PreviewBody) -> dict[str, Any]:
    lab = ensure_data_layout(data_root())
    try:
        return build_training_rows(_validated(body.config, lab), lab)[2]
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc
