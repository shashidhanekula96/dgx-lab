# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Scorer packs selected when an experiment starts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dgx_lab.experiments import repo_root
from dgx_lab.paths import load_yaml

_REQUIRED = ("id", "name", "tasks", "primary", "scorer_id", "metrics", "gates", "description")


def libraries_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "libraries"


def list_libraries(root: Path | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(libraries_dir(root).glob("*.yaml")):
        raw = load_yaml(path)
        missing = [key for key in _REQUIRED if key not in raw]
        if missing:
            raise ValueError(f"{path.name} missing {', '.join(missing)}")
        raw["tasks"] = [str(task) for task in raw.get("tasks") or []]
        raw["metrics"] = [str(metric) for metric in raw.get("metrics") or []]
        raw["gates"] = [str(gate) for gate in raw.get("gates") or []]
        out.append(raw)
    return out


def get_library(library_id: str, root: Path | None = None) -> dict[str, Any]:
    for library in list_libraries(root):
        if library["id"] == library_id:
            return library
    raise ValueError(f"Unknown library: {library_id}")


def library_for_task(task: str, root: Path | None = None) -> dict[str, Any]:
    matches = [
        library
        for library in list_libraries(root)
        if task in library["tasks"] and library.get("default", True) is not False
    ]
    if not matches:
        raise ValueError(f"No library scores task {task}")
    if len(matches) > 1:
        names = ", ".join(str(library["id"]) for library in matches)
        raise ValueError(f"Task {task} matches more than one library: {names}")
    return matches[0]


def require_library(library_id: str, task: str, root: Path | None = None) -> dict[str, Any]:
    library = get_library(library_id, root)
    if task not in library["tasks"]:
        raise ValueError(f"library {library_id} does not score task {task}")
    return library
