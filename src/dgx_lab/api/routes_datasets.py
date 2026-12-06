"""Dataset catalog, previews, downloads, and checks."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dgx_lab import jobs
from dgx_lab.api.common import _dataset_or_404, _mutate_error
from dgx_lab.catalog import delete_dataset, list_datasets
from dgx_lab.checks import cached_check
from dgx_lab.corpus import load_split, split_path
from dgx_lab.dataset_builder import (
    build_dataset,
    create_dataset_card,
    inspect_source,
    load_card,
    update_dataset_card,
)
from dgx_lab.scoring import case_prompt

router = APIRouter()


class InspectBody(BaseModel):
    source: str
    config: str | None = None


@router.get("/datasets")
def datasets() -> dict[str, Any]:
    return {"datasets": list_datasets()}


@router.delete("/datasets/{dataset_id}")
def dataset_delete(
    dataset_id: str,
    preview: bool = False,
    remove_catalog: bool = False,
    remove_local: bool = True,
) -> dict[str, Any]:
    try:
        return delete_dataset(
            dataset_id,
            preview=preview,
            remove_catalog=remove_catalog,
            remove_local=remove_local,
        )
    except (FileNotFoundError, KeyError, ValueError) as extra:
        raise _mutate_error(extra) from extra


@router.get("/datasets/{dataset_id}/preview")
def dataset_preview(dataset_id: str, split: str = "gold", limit: int = 5) -> dict[str, Any]:
    dataset_id = _dataset_or_404(dataset_id)
    if split not in {"train", "test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be train, test, or gold")
    limit = max(1, min(limit, 20))
    path = split_path(dataset_id, split)
    if not path.exists():
        return {"dataset_id": dataset_id, "split": split, "rows": []}
    rows = []
    for row in load_split(dataset_id, split)[:limit]:
        rows.append(
            {
                "id": row.get("id"),
                "prompt": case_prompt(row),
                "reference": row.get("reference"),
                **({"world": row["world"]} if isinstance(row.get("world"), dict) else {}),
                **({"fields": row["fields"]} if isinstance(row.get("fields"), dict) else {}),
            }
        )
    return {"dataset_id": dataset_id, "split": split, "rows": rows}


@router.get("/datasets/{dataset_id}/download")
def dataset_download(dataset_id: str, split: str = "gold") -> FileResponse:
    dataset_id = _dataset_or_404(dataset_id)
    if split not in {"train", "test", "gold"}:
        raise HTTPException(status_code=400, detail="split must be train, test, or gold")
    path = split_path(dataset_id, split)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Missing split {dataset_id}/{split}")
    return FileResponse(path, filename=f"{dataset_id}-{split}.jsonl", media_type="application/x-ndjson")


@router.get("/datasets/{dataset_id}/checks")
def dataset_checks(dataset_id: str) -> dict[str, Any]:
    dataset_id = _dataset_or_404(dataset_id)
    try:
        return cached_check(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/inspect")
def dataset_inspect(body: InspectBody) -> dict[str, Any]:
    try:
        return inspect_source(body.source, body.config)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/datasets")
def dataset_create(card: dict[str, Any]) -> dict[str, Any]:
    try:
        return create_dataset_card(card)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.put("/datasets/{dataset_id}")
def dataset_update(dataset_id: str, card: dict[str, Any]) -> dict[str, Any]:
    try:
        return update_dataset_card(dataset_id, card)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/datasets/{dataset_id}/build")
def dataset_build(dataset_id: str) -> dict[str, Any]:
    try:
        load_card(dataset_id)
        return jobs.submit(
            "dataset-build",
            f"dataset:{dataset_id}",
            lambda job: build_dataset(dataset_id, job=job),
            params={"dataset_id": dataset_id},
        )
    except (FileNotFoundError, KeyError, ValueError, jobs.JobBusy) as exc:
        raise _mutate_error(exc) from exc
