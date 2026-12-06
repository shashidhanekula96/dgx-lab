"""Run comparison and leaderboards."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from datetime import datetime
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from dgx_lab.api.common import _dataset_or_404, _mutate_error
from dgx_lab.catalog import list_models
from dgx_lab.matrix import kpi_matrix, matrix_rows
from dgx_lab.report import leaderboard
from dgx_lab.requirements import (
    delete_profile,
    evaluate_requirements,
    list_profiles,
    load_profile,
    save_profile,
    validate_profile,
)
from dgx_lab.significance import compare_significance
from dgx_lab.tracking import compare_runs, load_cases, load_run, read_json

router = APIRouter()


class CompareBody(BaseModel):
    left: str
    right: str


def _with_significance(payload: dict[str, Any]) -> dict[str, Any]:
    payload["significance"] = (
        compare_significance(payload["left"], payload["right"]) if payload["comparable"] else None
    )
    return payload


@router.get("/runs/{left}/compare/{right}")
def compare_endpoint(left: str, right: str) -> dict[str, Any]:
    try:
        return _with_significance(compare_runs(left, right))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/compare")
def compare_post(body: CompareBody) -> dict[str, Any]:
    try:
        return _with_significance(compare_runs(body.left, body.right))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/leaderboard")
def leaderboard_endpoint(
    dataset_id: str,
    split: str = "gold",
    library_id: str | None = None,
    row_limit: str | None = None,
) -> dict[str, Any]:
    dataset_id = _dataset_or_404(dataset_id)
    if split not in {"train", "test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be train, test, or gold")
    board = leaderboard(dataset_id, split)
    boards = board["boards"]
    if library_id:
        boards = [item for item in boards if item.get("library_id") == library_id]
    if row_limit is not None:
        if row_limit == "all":
            wanted: int | None = None
        else:
            try:
                wanted = int(row_limit)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail="row_limit must be all or a positive integer"
                ) from exc
            if wanted < 1:
                raise HTTPException(status_code=400, detail="row_limit must be all or a positive integer")
        boards = [item for item in boards if item.get("row_limit") == wanted]
    board["boards"] = boards
    return board


CSV_COLUMNS = [
    "model_id",
    "dataset_id",
    "split",
    "run_id",
    "runner",
    "status",
    "primary",
    "primary_value",
    "kpi_ok",
    "p50_latency_ms",
    "p95_latency_ms",
    "tokens_per_second",
    "j_per_1k_tokens",
    "peak_mem_gb",
    "load_s",
    "n",
    "row_limit",
    "library_id",
    "prompt_id",
    "variants",
    "created_at",
]


def _matrix(split: str, row_limit: str | None, library_id: str | None = None) -> dict[str, Any]:
    if split not in {"train", "test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be train, test, or gold")
    try:
        return kpi_matrix(split, row_limit, library_id or None)
    except ValueError as exc:
        raise _mutate_error(exc) from exc


@router.get("/matrix")
def matrix_endpoint(
    split: str = "gold", row_limit: str | None = None, library_id: str | None = None
) -> dict[str, Any]:
    return _matrix(split, row_limit, library_id)


@router.get("/matrix/export")
def matrix_export(
    format: str = "csv", split: str = "gold", row_limit: str | None = None, library_id: str | None = None
) -> Response:
    data = _matrix(split, row_limit, library_id)
    if format == "json":
        return Response(json.dumps(data, indent=2), media_type="application/json")
    if format != "csv":
        raise HTTPException(status_code=400, detail="format must be csv or json")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(matrix_rows(data))
    return Response(
        out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="matrix-{split}.csv"'},
    )


@router.get("/requirements")
def requirements_list() -> dict[str, Any]:
    return {"profiles": list_profiles()}


@router.get("/requirements/{profile_id}")
def requirements_get(profile_id: str) -> dict[str, Any]:
    try:
        return load_profile(profile_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/requirements")
def requirements_create(body: dict[str, Any]) -> dict[str, Any]:
    try:
        return save_profile(body, overwrite=False)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.put("/requirements/{profile_id}")
def requirements_update(profile_id: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        load_profile(profile_id)
        return save_profile({**body, "id": profile_id})
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.delete("/requirements/{profile_id}")
def requirements_delete(profile_id: str) -> dict[str, Any]:
    try:
        return delete_profile(profile_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


def _evaluate(profile: dict[str, Any], split: str | None, row_limit: str | None) -> dict[str, Any]:
    try:
        profile = validate_profile(profile)
        limit = row_limit or str(profile["row_limit"])
        data = _matrix(split or profile["split"], "" if limit == "any" else limit)
        return evaluate_requirements({**profile, "split": data["split"]}, data, list_models())
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/requirements/evaluate")
def requirements_evaluate_body(
    body: dict[str, Any], split: str | None = None, row_limit: str | None = None
) -> dict[str, Any]:
    return _evaluate(body, split, row_limit)


@router.post("/requirements/{profile_id}/evaluate")
def requirements_evaluate(
    profile_id: str, split: str | None = None, row_limit: str | None = None
) -> dict[str, Any]:
    try:
        profile = load_profile(profile_id)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc
    return _evaluate(profile, split, row_limit)


def _epoch_ms(value: Any) -> int:
    try:
        return int(datetime.fromisoformat(str(value)).timestamp() * 1000)
    except ValueError:
        return 0


@router.get("/runs/{run_id}/export/mlflow")
def run_export_mlflow(run_id: str) -> Response:
    try:
        loaded = load_run(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    meta = loaded["meta"]
    path = loaded["path"]
    metrics_path = path / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    started = _epoch_ms(meta.get("created_at"))
    ended = _epoch_ms(meta.get("updated_at")) or started
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(
            "meta.yaml",
            yaml.safe_dump(
                {
                    "artifact_uri": "artifacts",
                    "end_time": ended,
                    "experiment_id": "0",
                    "lifecycle_stage": "active",
                    "run_id": run_id,
                    "run_name": run_id,
                    "start_time": started,
                    "status": 3 if meta.get("status") in {"passed", "failed_kpi"} else 4,
                },
                sort_keys=True,
            ),
        )
        for key, value in meta.items():
            if isinstance(value, (str, int, float, bool)) and key not in {
                "run_id",
                "created_at",
                "updated_at",
            }:
                bundle.writestr(f"params/{key}", str(value))
        for key, value in (metrics if isinstance(metrics, dict) else {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                bundle.writestr(f"metrics/{key}", f"{ended} {value} 0\n")
        bundle.writestr("artifacts/cases.json", json.dumps(load_cases(path), indent=2))
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{run_id}-mlflow.zip"'},
    )
