# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Insights are one pass over the case log."""

from __future__ import annotations

from dgx_lab.insights import fail_reason, run_insights
from dgx_lab.libraries import get_library
from dgx_lab.monitoring import _num
from dgx_lab.pipeline import _unpack_prediction
from dgx_lab.report import _add_throughput_scalars, build_report
from dgx_lab.scoring import score_pair
from dgx_lab.tracking import create_run, write_json


def test_decision_token_rate() -> None:
    cases = [
        {
            "id": "a",
            "prompt": "p",
            "reference": "ORDER",
            "prediction": "ORDER",
            "latency_ms": 20.0,
            "completion_tokens": 1,
            **score_pair("categorize", "ORDER", "ORDER"),
        },
        {
            "id": "b",
            "prompt": "p",
            "reference": "ORDER",
            "prediction": "ACCOUNT",
            "latency_ms": 20.0,
            "completion_tokens": 1,
            **score_pair("categorize", "ACCOUNT", "ORDER"),
        },
    ]
    insights = run_insights(cases, task="categorize")
    assert insights["telemetry"]["tokens_per_second"] == 50.0
    assert insights["telemetry"]["total_latency_ms"] == 40.0
    _add_throughput_scalars(insights)
    names = {item["name"] for item in insights["kpi"]["scalars"]}
    assert {"tokens_per_second", "cases_per_second", "total_latency_ms"} <= names


def test_gpu_not_available_is_missing() -> None:
    assert _num("[N/A]") is None
    assert _num("N/A") is None
    assert _num("12.5") == 12.5


def test_fail_reason_and_percentiles() -> None:
    library = get_library("label-exact")
    cases = [
        {
            "id": "a",
            "prompt": "short",
            "reference": "Sports",
            "prediction": "Sports",
            "latency_ms": 10.0,
            **score_pair("categorize", "Sports", "Sports"),
        },
        {
            "id": "b",
            "prompt": "a longer prompt than the first",
            "reference": "Business",
            "prediction": "",
            "latency_ms": 90.0,
            **score_pair("categorize", "", "Business"),
        },
    ]
    insights = run_insights(
        cases,
        task="categorize",
        library=library,
        metrics={"n": 2, "success_rate": 0.5, "kpi": {"ok": False, "gates": []}},
    )
    assert insights["passed"] == 1
    assert insights["failed"] == 1
    assert insights["telemetry"]["p50"] == 50.0
    assert insights["telemetry"]["total_latency_ms"] == 100.0
    assert insights["telemetry"]["cases_per_second"] == 20.0
    assert insights["telemetry"]["tokens_per_second"] is None
    assert insights["telemetry"]["p95"] > 80
    assert insights["telemetry"]["p99"] > 80
    assert any(item["name"] == "empty_pred" and item["n"] == 1 for item in insights["fail_stack"])
    assert fail_reason(cases[1], "categorize") == "empty_pred"
    names = {gate["name"] for gate in insights["kpi"]["gates"]}
    assert "success_rate" in names
    assert any(not gate["applied"] for gate in insights["kpi"]["gates"])


def test_skip_none_latency() -> None:
    cases = [
        {
            "id": "a",
            "prompt": "x",
            "reference": "Sports",
            "prediction": "Sports",
            "ok": True,
            "exact": True,
            "f1": 1.0,
            "format_ok": True,
            "latency_ms": 10.0,
        },
        {
            "id": "b",
            "prompt": "y",
            "reference": "Sports",
            "prediction": "Sports",
            "ok": True,
            "exact": True,
            "f1": 1.0,
            "format_ok": True,
        },
    ]
    insights = run_insights(cases, task="categorize")
    assert insights["telemetry"]["n"] == 1
    assert insights["telemetry"]["p50"] == 10.0


def test_unpack_prompt_tokens() -> None:
    assert _unpack_prediction(("Sports", 3.0, 2, 5)) == ("Sports", 3.0, 2, 5)
    assert _unpack_prediction(("Sports", 3.0, 2))[3] is None


def test_build_report_includes_insights(tmp_path) -> None:
    cfg = tmp_path / "exp.yaml"
    cfg.write_text("name: insight-test\n", encoding="utf-8")
    run_id, dest = create_run(
        cfg, root=tmp_path, extra_meta={"task": "categorize", "library_id": "label-exact", "runner": "oracle"}
    )
    cases = [
        {
            "id": "a",
            "prompt": "q",
            "reference": "Sports",
            "prediction": "Sports",
            "latency_ms": 12.0,
            **score_pair("categorize", "Sports", "Sports"),
        }
    ]
    write_json(dest / "cases.json", cases)
    write_json(
        dest / "metrics.json",
        {
            "n": 1,
            "primary": "success_rate",
            "primary_value": 1.0,
            "success_rate": 1.0,
            "kpi": {"ok": True, "gates": []},
        },
    )
    report = build_report(run_id, tmp_path)
    assert report["insights"]["telemetry"]["p50"] == 12.0
    assert report["insights"]["kpi"]["gates"]
