# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Requirements profiles, evaluation and ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from compare_helpers import make_run

from dgx_lab.matrix import kpi_matrix
from dgx_lab.requirements import (
    delete_profile,
    evaluate_requirements,
    list_profiles,
    load_profile,
    save_profile,
    validate_profile,
)

MODELS = [{"id": "big", "params_b": 20}, {"id": "small", "params_b": 4}, {"id": "mid", "params_b": 8}]


@pytest.fixture(autouse=True)
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    return tmp_path


def _profile(*constraints: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"id": "p1", "split": "gold", "row_limit": "all", "constraints": list(constraints), **extra}


def _evaluate(lab: Path, profile: dict[str, Any]) -> dict[str, Any]:
    matrix = kpi_matrix("gold", "all", root=lab)
    matrix["models"] = [m for m in matrix["models"] if m["id"] in {c["id"] for c in MODELS}] or [
        {"id": c["id"]} for c in MODELS
    ]
    return evaluate_requirements(profile, matrix, MODELS, lab)


def _row(result: dict[str, Any], model_id: str) -> dict[str, Any]:
    return next(row for row in result["ranked"] if row["model_id"] == model_id)


def _seed(lab: Path) -> None:
    make_run(lab, "small", "support-category", 0.9, profile={"p95_latency_ms": 300})
    make_run(lab, "mid", "support-category", 0.95, profile={"p95_latency_ms": 900})
    make_run(lab, "big", "support-category", 0.97, profile={"p95_latency_ms": 100})


def test_pass_fail_and_ranking(lab: Path) -> None:
    _seed(lab)
    profile = _profile(
        {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.85},
        {"dataset": "support-category", "metric": "p95_latency_ms", "op": "<=", "value": 800},
    )
    result = _evaluate(lab, profile)
    small, mid, big = _row(result, "small"), _row(result, "mid"), _row(result, "big")
    assert small["meets_all"] and big["meets_all"] and not mid["meets_all"]
    assert mid["failures"] and "p95_latency_ms" in mid["failures"][0]
    assert [row["model_id"] for row in result["ranked"]][:3] == ["big", "small", "mid"]
    assert big["score"] == pytest.approx(0.97)
    assert big["coverage"] == 1.0
    assert all(
        set(check) >= {"constraint", "dataset", "actual", "threshold", "ok"} for check in big["checks"]
    )


def test_missing_cells_carry_request_body(lab: Path) -> None:
    _seed(lab)
    result = _evaluate(
        lab,
        _profile(
            {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.5},
            {"dataset": "support-intent", "metric": "exact_match", "op": ">=", "value": 0.5},
            row_limit=200,
        ),
    )
    row = _row(result, "big")
    assert not row["meets_all"]
    assert row["missing"] == [
        {"model_id": "big", "dataset_id": "support-intent", "split": "gold", "limit": 200}
    ]
    assert row["coverage"] == 0.5


def test_task_wide_and_star_constraints(lab: Path) -> None:
    make_run(lab, "small", "support-category", 0.9, profile={"p95_latency_ms": 300})
    make_run(lab, "small", "support-sentiment", 0.8, profile={"p95_latency_ms": 900})
    result = _evaluate(
        lab,
        _profile(
            {"task": "categorize", "metric": "exact_match", "op": ">=", "value": 0.7},
            {"dataset": "*", "metric": "p95_latency_ms", "op": "<=", "value": 500},
        ),
    )
    small = _row(result, "small")
    datasets = {check["dataset"] for check in small["checks"]}
    assert "support-category" in datasets and "support-sentiment" in datasets
    assert not small["meets_all"]
    assert any(
        "support-sentiment" in failure and "p95_latency_ms" in failure for failure in small["failures"]
    )


def test_weighted_score(lab: Path) -> None:
    make_run(lab, "small", "support-category", 0.9)
    make_run(lab, "small", "support-intent", 0.6)
    result = _evaluate(
        lab,
        _profile(
            {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.1},
            {"dataset": "support-intent", "metric": "exact_match", "op": ">=", "value": 0.1},
            weights={"support-category": 3},
        ),
    )
    assert _row(result, "small")["score"] == pytest.approx((3 * 0.9 + 0.6) / 4)


def test_model_field_constraint(lab: Path) -> None:
    _seed(lab)
    result = _evaluate(
        lab,
        _profile(
            {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.5},
            {"model": "params_b", "op": "<=", "value": 10},
        ),
    )
    assert not _row(result, "big")["meets_all"]
    assert "params_b" in _row(result, "big")["failures"][0]
    assert _row(result, "mid")["meets_all"]


def test_versus_next_tie_and_separation(lab: Path) -> None:
    same = [{"id": f"c{i}", "ok": i % 2 == 0, "exact": i % 2 == 0, "f1": 0.0} for i in range(40)]
    make_run(lab, "small", "support-category", 0.9, cases=same)
    make_run(lab, "mid", "support-category", 0.8, cases=same)
    profile = _profile({"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.5})
    versus = _evaluate(lab, profile)["ranked"][0]["versus_next"]
    assert versus["tie"] is True and versus["entries"][0]["dataset_id"] == "support-category"

    better = [{"id": f"c{i}", "ok": True, "exact": True, "f1": 1.0} for i in range(60)]
    worse = [{"id": f"c{i}", "ok": i < 30, "exact": i < 30, "f1": 0.0} for i in range(60)]
    make_run(lab, "small", "support-intent", 0.99, cases=better)
    make_run(lab, "mid", "support-intent", 0.5, cases=worse)
    profile = _profile({"dataset": "support-intent", "metric": "exact_match", "op": ">=", "value": 0.4})
    versus = _evaluate(lab, profile)["ranked"][0]["versus_next"]
    assert versus["tie"] is False


def test_validation_errors() -> None:
    ok = {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 1}
    for bad in (
        {"id": "Bad Id", "constraints": [ok]},
        {"id": "p", "constraints": []},
        {"id": "p", "split": "dev", "constraints": [ok]},
        {"id": "p", "row_limit": 0, "constraints": [ok]},
        {"id": "p", "constraints": [{**ok, "op": "=="}]},
        {"id": "p", "constraints": [{**ok, "task": "route"}]},
        {"id": "p", "constraints": [{"metric": "m", "op": ">=", "value": 1}]},
        {"id": "p", "constraints": [{**ok, "value": "high"}]},
        {"id": "p", "constraints": [{"dataset": "d", "op": ">=", "value": 1}]},
        {"id": "p", "constraints": [ok], "weights": {"d": 0}},
    ):
        with pytest.raises(ValueError):
            validate_profile(bad)


def test_profile_storage_roundtrip(tmp_path: Path) -> None:
    profile = _profile({"model": "params_b", "op": "<", "value": 9}, weights={"support-category": 2})
    saved = save_profile(profile, tmp_path)
    assert load_profile("p1", tmp_path) == saved
    assert [item["id"] for item in list_profiles(tmp_path)] == ["p1"]
    with pytest.raises(ValueError):
        save_profile(profile, tmp_path, overwrite=False)
    delete_profile("p1", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_profile("p1", tmp_path)


def test_shipped_example_is_valid() -> None:
    profile = load_profile("support-triage")
    assert profile["split"] == "gold" and len(profile["constraints"]) >= 4


def test_any_row_limit_matches_the_matrix_default(lab: Path) -> None:
    from fastapi.testclient import TestClient

    from dgx_lab.api.app import create_app

    make_run(lab, "small", "support-category", 0.9, row_limit=100)
    profile = _profile(
        {"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.8},
        row_limit="any",
    )
    assert validate_profile(profile)["row_limit"] == "any"
    client = TestClient(create_app(serve_frontend=False))
    any_rows = client.post("/api/requirements/evaluate", json=profile).json()
    small = next(row for row in any_rows["ranked"] if row["model_id"] == "small")
    assert small["meets_all"] and not small["missing"]
    all_rows = client.post("/api/requirements/evaluate", json={**profile, "row_limit": "all"}).json()
    # Only a 100-row run exists, so under "all" it does not count for this model.
    assert all(row["model_id"] != "small" or row["missing"] for row in all_rows["ranked"])
