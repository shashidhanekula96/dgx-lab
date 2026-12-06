# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Experiment registry — discover and describe YAML experiment configs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from dgx_lab.paths import assert_under, load_config
from dgx_lab.public_errors import public_message

EXPERIMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def experiments_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "experiments"


def list_experiments(root: Path | None = None) -> list[dict[str, Any]]:
    """List experiment YAML files (skip pure base overlays named ``base.yaml``)."""
    base = experiments_dir(root)
    if not base.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.yaml")):
        if path.name == "base.yaml":
            continue
        try:
            cfg = load_config(path)
        except Exception as exc:  # noqa: BLE001 — surface parse errors in registry
            out.append(
                {
                    "id": path.stem,
                    "path": str(path),
                    "error": public_message(exc, "could not read this experiment file"),
                }
            )
            continue
        out.append(
            {
                "id": path.stem,
                "name": cfg.get("name") or path.stem,
                "path": str(path),
                "extends": cfg.get("extends"),
                "model": (cfg.get("model") or {}).get("served_name")
                or (cfg.get("serve") or {}).get("model_name"),
                "promotion": cfg.get("promotion") or {},
                "resources": cfg.get("resources") or {},
            }
        )
    return out


def delete_experiment(
    experiment_id: str, *, root: Path | None = None, preview: bool = False
) -> dict[str, Any]:
    stem = experiment_id.removesuffix(".yaml")
    if stem == "base":
        raise ValueError("cannot delete base.yaml")
    directory = experiments_dir(root)
    path = directory / f"{stem}.yaml"
    if not path.exists():
        matches = [item for item in directory.glob(f"{stem}*.yaml") if item.stem != "base"]
        if len(matches) == 1:
            path = matches[0]
        else:
            raise FileNotFoundError(f"Unknown experiment: {experiment_id}")
    path = assert_under(path, directory)
    paths = [str(path)]
    if preview:
        return {"deleted": False, "preview": True, "paths": paths}
    path.unlink()
    return {"deleted": True, "paths": paths}


def get_experiment(experiment_id: str, root: Path | None = None) -> dict[str, Any]:
    if not EXPERIMENT_ID_RE.match(experiment_id):
        raise FileNotFoundError(f"Unknown experiment: {experiment_id}")
    path = experiments_dir(root) / f"{experiment_id}.yaml"
    if not path.exists():
        # allow full stem match with hyphens already in id
        matches = list(experiments_dir(root).glob(f"{experiment_id}*.yaml"))
        if len(matches) == 1:
            path = matches[0]
        else:
            raise FileNotFoundError(f"Unknown experiment: {experiment_id}")
    path = assert_under(path, experiments_dir(root))
    cfg = load_config(path)
    return {
        "id": path.stem,
        "path": str(path),
        "config": cfg,
    }
