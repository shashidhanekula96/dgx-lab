# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model x dataset KPI matrix: the newest comparable run in every cell."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dgx_lab.catalog import list_datasets, list_models
from dgx_lab.report import _metrics, comparable_groups
from dgx_lab.settings import settings_label
from dgx_lab.tracking import read_json, row_limit_value, run_dir

PROFILE_KEYS = ("p50_latency_ms", "p95_latency_ms", "tokens_per_second")
OPTIONAL_KEYS = ("j_per_1k_tokens", "peak_mem_gb", "load_s")


def parse_row_limit(value: int | str | None) -> tuple[bool, int | None]:
    """Returns (filter_active, limit). None means any row limit, ``all`` means the whole split."""
    if value is None or value == "":
        return False, None
    if value == "all":
        return True, None
    limit = int(value)
    if limit < 1:
        raise ValueError("row_limit must be all or a positive integer")
    return True, limit


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _profile(path: Path) -> dict[str, Any]:
    target = path / "profile.json"
    if not target.exists():
        return {}
    data = read_json(target)
    return data if isinstance(data, dict) else {}


def run_settings_label(meta: dict[str, Any], reasoning: bool = False) -> str:
    """The stored label, or one rebuilt from the stored generation for runs scored before labels existed."""
    if isinstance(meta.get("settings_label"), str):
        return meta["settings_label"]
    generation = meta.get("generation") if isinstance(meta.get("generation"), dict) else {}
    return settings_label(
        generation,
        reasoning=reasoning,
        system_prompt=generation.get("system_prompt"),
        prompt_id=meta.get("prompt_id"),
    )


def _variant_key(cell: dict[str, Any]) -> tuple[Any, Any]:
    return cell["prompt_sha"], cell["config_sha"]


def _cell(meta: dict[str, Any], root: Path | None, reasoning: bool = False) -> dict[str, Any] | None:
    path = run_dir(str(meta["run_id"]), root)
    metrics = _metrics(path)
    if not metrics or metrics.get("primary_value") is None:
        return None
    profile = _profile(path)
    kpi = metrics.get("kpi")
    cell: dict[str, Any] = {key: value for key, value in metrics.items() if _number(value)}
    cell.update(
        {
            "run_id": meta["run_id"],
            "runner": meta.get("runner"),
            "status": meta.get("status"),
            "primary": metrics.get("primary"),
            "primary_value": float(metrics["primary_value"]),
            "kpi_ok": kpi.get("ok") if isinstance(kpi, dict) else None,
            "created_at": meta.get("created_at"),
            "library_id": meta.get("library_id"),
            "row_limit": meta.get("row_limit"),
            "prompt_id": meta.get("prompt_id"),
            "prompt_sha": meta.get("prompt_sha"),
            "config_sha": meta.get("config_sha"),
            "settings_label": run_settings_label(meta, reasoning),
        }
    )
    for key in PROFILE_KEYS:
        cell[key] = profile[key] if _number(profile.get(key)) else cell.get(key)
    for key in OPTIONAL_KEYS:
        value = meta.get(key) if _number(meta.get(key)) else metrics.get(key)
        cell[key] = value if _number(value) else None
    return cell


def _newest(items: list[dict[str, Any]]) -> dict[str, Any]:
    return max(items, key=lambda cell: (str(cell.get("created_at") or ""), str(cell["run_id"])))


def _identity(meta: dict[str, Any]) -> tuple[Any, ...]:
    return meta.get("library_id"), meta.get("dataset_sha256"), row_limit_value(meta)


def _pick(metas: list[dict[str, Any]], root: Path | None, reasoning: bool = False) -> dict[str, Any] | None:
    """The newest run fixes library, file hash and row limit. Within that, newest per (prompt_sha, config_sha)."""
    pairs = [(meta, cell) for meta in metas if (cell := _cell(meta, root, reasoning)) is not None]
    if not pairs:
        return None
    head_meta = _newest([{**cell, "_meta": meta} for meta, cell in pairs])["_meta"]
    ident = _identity(head_meta)
    by_variant: dict[Any, list[dict[str, Any]]] = {}
    for meta, cell in pairs:
        if _identity(meta) == ident:
            by_variant.setdefault(_variant_key(cell), []).append(cell)
    newest = {key: _newest(cells) for key, cells in by_variant.items()}
    head_key = _variant_key(next(cell for meta, cell in pairs if meta is head_meta))
    cell = dict(newest[head_key])
    others = sorted(
        (c for key, c in newest.items() if key != head_key),
        key=lambda c: str(c["created_at"] or ""),
        reverse=True,
    )
    cell["variants"] = [
        {
            "run_id": c["run_id"],
            "prompt_id": c["prompt_id"],
            "prompt_sha": c["prompt_sha"],
            "config_sha": c["config_sha"],
            "settings_label": c["settings_label"],
            "primary_value": c["primary_value"],
            "created_at": c["created_at"],
        }
        for c in others
    ]
    return cell


REFERENCE_RUNNERS = {"oracle": "Oracle (ceiling)", "baseline": "Baseline (floor)"}


def kpi_matrix(
    split: str = "gold",
    row_limit: int | str | None = None,
    library_id: str | None = None,
    root: Path | None = None,
    include_empty: bool = True,
    config_root: Path | None = None,
) -> dict[str, Any]:
    active, limit = parse_row_limit(row_limit)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for (dataset_id, _digest, lib, group_limit), metas in comparable_groups(split, None, root).items():
        if library_id and lib != library_id:
            continue
        if active and group_limit != limit:
            continue
        for meta in metas:
            # Oracle and baseline load no model: they are the ceiling and floor rows, not the model's score.
            row = str(meta.get("runner")) if meta.get("runner") in REFERENCE_RUNNERS else meta.get("model_id")
            if row:
                buckets.setdefault((str(row), dataset_id), []).append(meta)

    cards = {str(card["id"]): card for card in list_models(lab_root=root, config_root=config_root)}
    model_ids = list(cards) + sorted({model for model, _ in buckets} - set(cards) - set(REFERENCE_RUNNERS))
    references = [runner for runner in REFERENCE_RUNNERS if any(model == runner for model, _ in buckets)]
    seen = {dataset for _, dataset in buckets}
    datasets: list[dict[str, Any]] = []
    for card in list_datasets(lab_root=root, config_root=config_root, materialize=False):
        dataset_id = str(card["id"])
        if dataset_id in seen or include_empty:
            datasets.append(
                {
                    "id": dataset_id,
                    "name": card["name"],
                    "task": card.get("task"),
                    "empty": dataset_id not in seen,
                }
            )
    known = {item["id"] for item in datasets}
    datasets += [{"id": ds, "name": ds, "task": None, "empty": False} for ds in sorted(seen - known)]

    cells: dict[str, dict[str, Any]] = {}
    for (model_id, dataset_id), metas in buckets.items():
        cell = _pick(metas, root, bool((cards.get(model_id) or {}).get("reasoning")))
        if cell:
            cells.setdefault(model_id, {})[dataset_id] = cell
    return {
        "split": split,
        "row_limit": ("all" if limit is None else limit) if active else None,
        "models": [
            {
                "id": mid,
                "name": cards[mid]["name"] if mid in cards else mid,
                "params_b": cards[mid].get("params_b") if mid in cards else None,
                "size_gb": cards[mid].get("size_gb") if mid in cards else None,
            }
            for mid in model_ids
        ]
        + [
            {
                "id": runner,
                "name": REFERENCE_RUNNERS[runner],
                "params_b": None,
                "size_gb": None,
                "reference": True,
            }
            for runner in references
        ],
        "datasets": datasets,
        "cells": cells,
    }


def matrix_rows(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_id, per_dataset in matrix["cells"].items():
        for dataset_id, cell in per_dataset.items():
            flat = {k: v for k, v in cell.items() if k != "variants"}
            rows.append(
                {
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "split": matrix["split"],
                    **flat,
                    "variants": len(cell.get("variants") or []),
                }
            )
    return rows
