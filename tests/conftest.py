"""Pytest selectors for the configurable model × dataset matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("model-dataset matrix")
    group.addoption(
        "--matrix-config",
        default="configs/testing/model-dataset-matrix.yaml",
        help="YAML defaults for the live model × dataset matrix.",
    )
    group.addoption("--model", action="append", default=None, help="Select model id; repeatable.")
    group.addoption("--dataset", action="append", default=None, help="Select dataset id; repeatable.")
    group.addoption("--split", choices=("train", "test", "gold"), default=None)
    group.addoption("--limit", type=int, default=None, help="Rows per matrix pair; omit for YAML default.")
    group.addoption(
        "--decision-adapter",
        choices=("auto", "none", "reference-choice"),
        default=None,
        help="Override the decision-model input adapter from the matrix YAML.",
    )


def _read_matrix(path_value: str) -> dict[str, Any]:
    path = Path(path_value)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    if not isinstance(config, dict):
        raise pytest.UsageError(f"matrix config must contain a YAML mapping: {path}")
    return config


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    names = ("model_id", "dataset_id", "split", "limit", "decision_adapter")
    if not set(names).issubset(metafunc.fixturenames):
        return
    config = _read_matrix(metafunc.config.getoption("--matrix-config"))
    selected_models = metafunc.config.getoption("--model") or config.get("models") or []
    selected_datasets = metafunc.config.getoption("--dataset") or config.get("datasets") or []
    split = metafunc.config.getoption("--split") or config.get("split", "gold")
    limit = metafunc.config.getoption("--limit")
    if limit is None:
        limit = config.get("limit")
    adapter = metafunc.config.getoption("--decision-adapter") or str(config.get("decision_adapter") or "auto")
    if not selected_models or not selected_datasets:
        raise pytest.UsageError("matrix config must select at least one model and one dataset")
    if split not in {"train", "test", "gold"}:
        raise pytest.UsageError(f"invalid matrix split: {split}")
    if limit is not None and int(limit) < 1:
        raise pytest.UsageError("matrix limit must be positive or null")
    if adapter not in {"auto", "none", "reference-choice"}:
        raise pytest.UsageError(f"invalid decision_adapter: {adapter}")
    cases = [
        pytest.param(model_id, dataset_id, split, limit, adapter, id=f"{model_id}__{dataset_id}")
        for model_id in selected_models
        for dataset_id in selected_datasets
    ]
    metafunc.parametrize(names, cases)
