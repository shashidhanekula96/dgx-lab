# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Quality metrics are recomputed from the case log."""

from __future__ import annotations

import pytest

from dgx_lab.libraries import get_library, require_library
from dgx_lab.scoring import aggregate_metrics, score_pair


def _label_case(case_id: str, gold: str, pred: str, prompt: str) -> dict:
    scored = score_pair("categorize", pred, gold)
    return {
        "id": case_id,
        "prompt": prompt,
        "reference": gold,
        "prediction": pred,
        "latency_ms": 1.0,
        **scored,
    }


def test_oracle_label_interval_and_confusion() -> None:
    library = get_library("label-exact")
    cases = [
        _label_case("a", "Sports", "Sports", "short"),
        _label_case("b", "Business", "Business", "a longer prompt than the first"),
    ]
    metrics = aggregate_metrics(cases, library)
    assert metrics["accuracy"] == 1.0
    assert metrics["p95_latency_ms"] == 1.0
    assert metrics["max_latency_ms"] == 1.0
    assert metrics["interval"]["low"] == 1.0
    assert metrics["interval"]["high"] == 1.0
    assert metrics["interval"]["seed"] == 0
    assert all(row["gold"] == row["predicted"] for row in metrics["confusion"])
    again = aggregate_metrics(cases, library)
    assert again["interval"] == metrics["interval"]
    assert again["slices"] == metrics["slices"]


def test_one_miss_moves_accuracy_by_one_over_n() -> None:
    library = get_library("label-exact")
    cases = [
        _label_case("a", "Sports", "Sports", "short"),
        _label_case("b", "Business", "Sports", "a longer prompt than the first"),
    ]
    metrics = aggregate_metrics(cases, library)
    assert metrics["accuracy"] == 0.5
    assert any(
        row["gold"] == "business" and row["predicted"] == "sports" and row["n"] == 1
        for row in metrics["confusion"]
    )
    business = next(row for row in metrics["per_class"] if row["label"] == "business")
    assert business["recall"] == 0.0


def test_summarize_pack_rejected_for_labels() -> None:
    try:
        require_library("token-overlap", "categorize")
    except ValueError as exc:
        assert "does not score" in str(exc)
    else:
        raise AssertionError("expected a library mismatch")


def test_rouge1_matches_unigram_f1() -> None:
    scored = score_pair("summarize", "the lab gate passed", "the lab gate passed")
    assert scored["ok"] is True
    assert scored["rouge1"] == scored["f1"] == 1.0


def test_p95_latency_from_cases() -> None:
    library = get_library("label-exact")
    cases = [
        {**_label_case("a", "Sports", "Sports", "short"), "latency_ms": 10.0},
        {**_label_case("b", "Business", "Business", "a longer prompt than the first"), "latency_ms": 90.0},
    ]
    metrics = aggregate_metrics(cases, library)
    assert metrics["mean_latency_ms"] == 50.0
    assert metrics["p95_latency_ms"] == pytest.approx(86.0)
    assert metrics["max_latency_ms"] == 90.0
