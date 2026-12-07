# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""KPI matrix: newest comparable run per (model, dataset)."""

from __future__ import annotations

from pathlib import Path

import pytest
from compare_helpers import make_run

from dgx_lab.matrix import kpi_matrix, matrix_rows
from dgx_lab.report import leaderboard


@pytest.fixture(autouse=True)
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    return tmp_path


def test_newest_comparable_run_wins(lab: Path) -> None:
    make_run(lab, "qwen3-8b", "support-category", 0.5, created_at="2026-01-01T00:00:00+00:00")
    new = make_run(
        lab,
        "qwen3-8b",
        "support-category",
        0.7,
        created_at="2026-01-02T00:00:00+00:00",
        profile={"p50_latency_ms": 10.0, "p95_latency_ms": 40.0, "tokens_per_second": 99.0},
        metrics={"mean_f1": 0.66},
    )
    cell = kpi_matrix("gold", root=lab)["cells"]["qwen3-8b"]["support-category"]
    assert cell["run_id"] == new
    assert cell["primary_value"] == 0.7
    assert cell["p95_latency_ms"] == 40.0
    assert cell["tokens_per_second"] == 99.0
    assert cell["mean_f1"] == 0.66
    assert cell["kpi_ok"] is True
    assert cell["variants"] == []


def test_missing_profile_and_optional_fields_tolerated(lab: Path) -> None:
    make_run(lab, "qwen3-8b", "support-intent", 0.4)
    cell = kpi_matrix("gold", root=lab)["cells"]["qwen3-8b"]["support-intent"]
    assert cell["p95_latency_ms"] is None
    assert cell["j_per_1k_tokens"] is None
    assert cell["peak_mem_gb"] is None


def test_optional_fields_from_meta_and_metrics(lab: Path) -> None:
    make_run(
        lab, "qwen3-8b", "support-intent", 0.4, meta_extra={"load_s": 12.5}, metrics={"peak_mem_gb": 20.0}
    )
    cell = kpi_matrix("gold", root=lab)["cells"]["qwen3-8b"]["support-intent"]
    assert cell["load_s"] == 12.5
    assert cell["peak_mem_gb"] == 20.0


def test_row_limit_and_sha_are_separate(lab: Path) -> None:
    make_run(lab, "qwen3-8b", "support-category", 0.9, row_limit=100)
    make_run(lab, "qwen3-8b", "support-category", 0.6, created_at="2026-01-03T00:00:00+00:00")
    assert (
        kpi_matrix("gold", "all", root=lab)["cells"]["qwen3-8b"]["support-category"]["primary_value"] == 0.6
    )
    assert kpi_matrix("gold", 100, root=lab)["cells"]["qwen3-8b"]["support-category"]["primary_value"] == 0.9
    assert "qwen3-8b" not in kpi_matrix("gold", 50, root=lab)["cells"]
    make_run(lab, "qwen3-8b", "support-category", 0.1, sha="sha-b", created_at="2026-01-04T00:00:00+00:00")
    cell = kpi_matrix("gold", "all", root=lab)["cells"]["qwen3-8b"]["support-category"]
    assert cell["primary_value"] == 0.1
    assert cell["variants"] == []


def test_prompt_variants(lab: Path) -> None:
    make_run(lab, "qwen3-8b", "support-category", 0.5, created_at="2026-01-01T00:00:00+00:00")
    make_run(
        lab, "qwen3-8b", "support-category", 0.8, prompt_sha="p1", created_at="2026-01-02T00:00:00+00:00"
    )
    make_run(
        lab, "qwen3-8b", "support-category", 0.7, prompt_sha="p2", created_at="2026-01-03T00:00:00+00:00"
    )
    cell = kpi_matrix("gold", root=lab)["cells"]["qwen3-8b"]["support-category"]
    assert cell["prompt_sha"] == "p2"
    assert [v["prompt_sha"] for v in cell["variants"]] == ["p1", None]


def test_settings_variants(lab: Path) -> None:
    old_generation = {"temperature": 0, "max_tokens": 128, "thinking": False, "system_prompt": ""}
    old = make_run(
        lab,
        "qwen3-8b",
        "support-category",
        0.6,
        created_at="2026-01-01T00:00:00+00:00",
        meta_extra={"config_sha": "c-old", "generation": old_generation},
    )
    make_run(
        lab,
        "qwen3-8b",
        "support-category",
        0.65,
        created_at="2026-01-02T00:00:00+00:00",
        meta_extra={"config_sha": "c-old", "generation": old_generation},
    )
    new = make_run(
        lab,
        "qwen3-8b",
        "support-category",
        0.7,
        created_at="2026-01-03T00:00:00+00:00",
        meta_extra={
            "config_sha": "c-new",
            "settings_label": "thinking on · temp 0 · 1024 tokens · concurrency 8",
        },
    )
    cell = kpi_matrix("gold", root=lab)["cells"]["qwen3-8b"]["support-category"]
    assert cell["run_id"] == new and cell["config_sha"] == "c-new"
    assert cell["settings_label"] == "thinking on · temp 0 · 1024 tokens · concurrency 8"
    assert len(cell["variants"]) == 1
    variant = cell["variants"][0]
    assert variant["config_sha"] == "c-old" and variant["primary_value"] == 0.65 and variant["run_id"] != old
    assert variant["settings_label"] == "thinking off · temp 0 · 128 tokens · concurrency 1"


def test_models_datasets_and_unknown_ids(lab: Path) -> None:
    make_run(lab, "mystery-model", "mystery-data", 0.3)
    data = kpi_matrix("gold", root=lab)
    assert "mystery-model" in {m["id"] for m in data["models"]}
    ids = {d["id"] for d in data["datasets"]}
    assert "mystery-data" in ids and "support-category" in ids
    trimmed = kpi_matrix("gold", root=lab, include_empty=False)
    assert {d["id"] for d in trimmed["datasets"]} == {"mystery-data"}
    assert matrix_rows(data)[0]["model_id"] == "mystery-model"


def test_library_filter(lab: Path) -> None:
    make_run(lab, "qwen3-8b", "support-category", 0.5, library_id="token-overlap")
    assert kpi_matrix("gold", library_id="label-exact", root=lab)["cells"] == {}
    assert "qwen3-8b" in kpi_matrix("gold", library_id="token-overlap", root=lab)["cells"]


def test_leaderboard_unchanged(lab: Path) -> None:
    a = make_run(lab, "m1", "support-category", 0.5, created_at="2026-01-01T00:00:00+00:00")
    b = make_run(lab, "m2", "support-category", 0.9, created_at="2026-01-02T00:00:00+00:00")
    make_run(lab, "m3", "support-category", 0.2, sha="other", row_limit=10)
    board = leaderboard("support-category", "gold", lab)
    assert len(board["boards"]) == 2
    main = next(item for item in board["boards"] if item["row_limit"] is None)
    assert [row["run_id"] for row in main["runs"]] == [b, a]
    assert main["dataset_sha256"] == "sha-a" and main["library_id"] == "label-exact"
    assert set(main) == {"dataset_sha256", "library_id", "row_limit", "primary", "newest", "runs"}


def test_oracle_and_baseline_are_reference_rows(lab: Path) -> None:
    from dgx_lab.requirements import evaluate_requirements

    make_run(lab, "qwen3-8b", "support-category", 1.0, meta_extra={"runner": "oracle"})
    make_run(lab, "qwen3-8b", "support-category", 0.2, meta_extra={"runner": "baseline"})
    scored = make_run(lab, "laya", "support-category", 0.6, meta_extra={"runner": "decision"})
    matrix = kpi_matrix("gold", root=lab)
    assert "support-category" not in matrix["cells"].get("qwen3-8b", {})
    assert matrix["cells"]["oracle"]["support-category"]["primary_value"] == 1.0
    assert matrix["cells"]["baseline"]["support-category"]["primary_value"] == 0.2
    assert matrix["cells"]["laya"]["support-category"]["run_id"] == scored
    refs = [m["id"] for m in matrix["models"] if m.get("reference")]
    assert refs == ["oracle", "baseline"]
    profile = {
        "id": "p",
        "constraints": [{"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.5}],
    }
    ranked = evaluate_requirements(profile, matrix, [])["ranked"]
    assert {row["model_id"] for row in ranked}.isdisjoint({"oracle", "baseline"})
    assert ranked[0]["model_id"] == "laya"
