"""Synthetic run records for the compare tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from dgx_lab.tracking import create_run, read_json, update_run_status, write_json


def make_run(
    tmp_path: Path,
    model_id: str,
    dataset_id: str,
    primary_value: float,
    *,
    created_at: str = "2026-01-01T00:00:00+00:00",
    row_limit: Any = None,
    sha: str = "sha-a",
    library_id: str = "label-exact",
    prompt_sha: str | None = None,
    metrics: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    cases: list[dict[str, Any]] | None = None,
    meta_extra: dict[str, Any] | None = None,
    primary: str = "exact_match",
    split: str = "gold",
) -> str:
    config = tmp_path / "exp.yaml"
    config.write_text(yaml.safe_dump({"name": "exp"}), encoding="utf-8")
    extra = {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "split": split,
        "library_id": library_id,
        "dataset_sha256": sha,
        "runner": "model",
        "task": "categorize",
        **({"row_limit": row_limit} if row_limit is not None else {}),
        **({"prompt_sha": prompt_sha} if prompt_sha else {}),
        **(meta_extra or {}),
    }
    run_id, dest = create_run(config, root=tmp_path, extra_meta=extra)
    body = {
        "primary": primary,
        "primary_value": primary_value,
        "n": 10,
        "kpi": {"ok": True, "gates": []},
        **(metrics or {}),
    }
    update_run_status(run_id, "passed", root=tmp_path, metrics=body)
    meta = read_json(dest / "meta.json")
    meta["created_at"] = created_at
    write_json(dest / "meta.json", meta)
    if profile is not None:
        write_json(dest / "profile.json", profile)
    if cases is not None:
        write_json(dest / "cases.json", cases)
    return run_id
