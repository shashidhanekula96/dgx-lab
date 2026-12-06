# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""GET /api/runs/{id}/details: shape on new and old runs, each diagnosis rule, and the slopes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from compare_helpers import make_run
from fastapi.testclient import TestClient
from pipeline_helpers import chat_server, fake_power, make_dataset, mock_endpoint

from dgx_lab.api.app import create_app
from dgx_lab.pipeline import run_pipeline
from dgx_lab.run_details import diagnose, quality_summary, run_details, slope


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize", rows=8)
    fake_power(monkeypatch)
    return root


def test_new_style_run_shape(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, transport = chat_server(content="billing", completion_tokens=2, prompt_tokens=30)
    mock_endpoint(monkeypatch, transport)
    run = run_pipeline(
        model_id="qwen3-8b", dataset_id="tickets", root=lab, generation={"thinking": False, "concurrency": 2}
    )
    client = TestClient(create_app(serve_frontend=False))
    body = client.get(f"/api/runs/{run['run_id']}/details").json()
    assert set(body) == {"run_id", "settings", "timing", "energy", "quality"}
    settings = body["settings"]
    assert settings["model"]["id"] == "qwen3-8b" and settings["model"]["reasoning"] is True
    assert settings["generation"] == {
        "temperature": 0,
        "max_tokens": 128,
        "concurrency": 2,
        "thinking": False,
    }
    assert settings["system_prompt"] == "" and settings["prompt"] is None
    assert settings["request_example"]["params"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert settings["scorer"]["id"] == "label-exact" and "accuracy" in settings["scorer"]["definitions"]
    assert settings["dataset"] == {
        "id": "tickets",
        "task": "categorize",
        "split": "gold",
        "rows": 8,
        "sha256": settings["dataset"]["sha256"],
    }
    timing = body["timing"]
    assert timing["rows"] == 8 and timing["concurrency"] == 2 and timing["wall_s"] > 0
    assert set(timing["latency_ms"]) == {"mean", "p50", "p95", "p99", "max"}
    assert timing["tokens"]["completion_total"] == 16 and timing["tokens"]["prompt_mean"] == 30
    assert len(timing["series"]) == 8 and len(timing["slowest"]) == 8
    assert timing["ms_per_completion_token"] is None
    assert body["energy"]["power_timeline"]
    quality = body["quality"]
    assert quality["summary"].startswith("4 of 8 correct (50.0%")
    assert quality["primary"]["name"] == "accuracy" and len(quality["primary"]["ci"]) == 2
    assert quality["confusions"] == [{"gold": "tech", "pred": "billing", "n": 4}]
    assert quality["by_class"][0]["label"] == "tech"
    assert quality["miss_reasons"] == [{"name": "wrong_label", "n": 4}]
    assert len(quality["worst_cases"]) == 4 and quality["worst_cases"][0]["reason"] == "wrong_label"
    assert quality["lift"] == {"over_floor": None, "gap_to_ceiling": None}
    assert client.get("/api/runs/no-such-run/details").status_code == 404


def test_old_style_run_without_new_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    cases = [
        {
            "id": f"c{i}",
            "prompt": "p" * (10 + i),
            "reference": "a",
            "prediction": "a" if i % 2 else "b",
            "ok": bool(i % 2),
            "exact": bool(i % 2),
            "f1": float(i % 2),
            "format_ok": True,
            "latency_ms": 100.0 + i,
        }
        for i in range(6)
    ]
    run_id = make_run(
        tmp_path,
        "qwen3-8b",
        "tickets",
        0.5,
        cases=cases,
        profile={"started_at": "2026-01-01T00:00:00+00:00", "finished_at": "2026-01-01T00:00:01+00:00"},
        meta_extra={
            "runner": "endpoint",
            "generation": {"temperature": 0, "max_tokens": 128, "system_prompt": ""},
        },
    )
    body = run_details(run_id, tmp_path)
    assert body["settings"]["request_example"] is None
    assert body["settings"]["generation"]["concurrency"] == 1
    assert body["energy"] == {
        "energy_j": None,
        "mean_power_w": None,
        "peak_mem_gb": None,
        "j_per_1k_tokens": None,
        "power_timeline": None,
    }
    assert body["timing"]["wall_s"] == 1.0 and body["timing"]["tokens"]["completion_total"] is None
    assert body["timing"]["by_prompt_tokens"] == [] and body["timing"]["ms_per_completion_token"] is None
    assert body["quality"]["confusions"] == [] and body["quality"]["by_class"] == []
    worst = body["quality"]["worst_cases"]
    assert [case["id"] for case in worst] == ["c4", "c2", "c0"]


def _timing(**overrides: Any) -> dict[str, Any]:
    timing: dict[str, Any] = {
        "concurrency": 8,
        "parallelism": 6.0,
        "latency_ms": {"mean": 200.0, "p50": 200.0, "p95": 250.0},
        "tokens": {"completion_mean": 10.0},
        "ms_per_completion_token": None,
        "ms_per_100_prompt_tokens": None,
        "slowest": [],
    }
    timing.update(overrides)
    return timing


def _texts(timing: dict[str, Any], cases: list[dict[str, Any]] | None = None, **kwargs: Any) -> list[str]:
    args = {"cases": cases or [], "generation": {}, "reasoning": False, "mean_power_w": 39.0, **kwargs}
    return [line["text"] for line in diagnose(timing, **args)]


def test_quiet_run_has_no_findings() -> None:
    assert _texts(_timing()) == []


def test_serial_rule() -> None:
    texts = _texts(_timing(concurrency=1, parallelism=0.99))
    assert texts == [
        "Requests ran one at a time. The server was idle between them (GPU averaged 39 W). "
        "Set concurrency 8 or more to score faster."
    ]
    assert "GPU averaged" not in _texts(_timing(concurrency=1, parallelism=0.99), mean_power_w=None)[0]
    assert _texts(_timing(concurrency=8, parallelism=0.99)) == []
    assert _texts(_timing(concurrency=1, parallelism=1.5)) == []


def test_short_output_rule() -> None:
    short = _timing(tokens={"completion_mean": 2.0})
    assert _texts(short) == [
        "Each request is short (2.0 output tokens). Time is per-request overhead, not generation."
    ]
    steep = _timing(tokens={"completion_mean": 2.0}, ms_per_completion_token=75.0)
    assert _texts(steep) == [
        "Generation dominates: about 75 ms per output token (13 tokens/s), about 75% of each request."
    ]


def test_generation_rule() -> None:
    long = _timing(tokens={"completion_mean": 100.0}, ms_per_completion_token=1.5)
    assert _texts(long) == [
        "Generation dominates: about 1.5 ms per output token (667 tokens/s), about 75% of each request."
    ]
    assert _texts(_timing(tokens={"completion_mean": 20.0}, ms_per_completion_token=1.0)) == []


def test_thinking_rule() -> None:
    timing = _timing(tokens={"completion_mean": 600.0})
    assert _texts(timing, generation={"temperature": 0}, reasoning=True, no_thinking_tokens=3.0) == [
        "Thinking is on. Outputs average 600 tokens, 200 times a no-thinking run."
    ]
    assert _texts(timing, generation={"thinking": False}, reasoning=True) == []
    assert _texts(timing, generation={"thinking": True}, reasoning=False) == []
    assert _texts(timing, generation={"thinking": True}, reasoning=True) == [
        "Thinking is on. Outputs average 600 tokens."
    ]


def test_uneven_rule_names_the_cause() -> None:
    cases = [{"prompt_tokens": 50, "completion_tokens": 5} for _ in range(20)]
    long_prompts = [{"prompt_tokens": 400, "completion_tokens": 5}]
    uneven = _timing(latency_ms={"mean": 300.0, "p50": 100.0, "p95": 500.0}, slowest=long_prompts)
    assert _texts(uneven, cases + long_prompts) == [
        "Latency is uneven (p95 is 5.0 times p50). The slowest rows have long prompts."
    ]
    long_outputs = [{"prompt_tokens": 50, "completion_tokens": 90}]
    assert (
        "long outputs"
        in _texts(
            _timing(latency_ms={"mean": 300.0, "p50": 100.0, "p95": 500.0}, slowest=long_outputs),
            cases + long_outputs,
        )[0]
    )
    same = _texts(_timing(latency_ms={"mean": 300.0, "p50": 100.0, "p95": 500.0}, slowest=cases[:3]), cases)
    assert "all the same size" in same[0]


def test_prompt_cost_rule_needs_a_wide_prompt_range() -> None:
    wide = [{"prompt_tokens": 50}, {"prompt_tokens": 900}]
    assert _texts(_timing(ms_per_100_prompt_tokens=40.0), wide) == ["Long prompts add 40 ms per 100 tokens."]
    narrow = [{"prompt_tokens": 50}, {"prompt_tokens": 70}]
    assert _texts(_timing(ms_per_100_prompt_tokens=40.0), narrow) == []
    assert _texts(_timing(ms_per_100_prompt_tokens=5.0), wide) == []


def test_slope() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]
    assert slope(xs, [10.0 + 5.0 * x for x in xs]) == pytest.approx(5.0)
    assert slope([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) is None
    assert slope([1.0, 2.0], [1.0, 2.0]) is None


def test_quality_summaries_by_task() -> None:
    cases = [{"ok": True, "exact": True}, {"ok": False, "exact": False}]
    metrics = {
        "primary": "mean_f1",
        "primary_value": 0.5,
        "mean_f1": 0.5,
        "interval": {"low": 0.1, "high": 0.9},
    }
    assert (
        quality_summary("extract", metrics, cases)
        == "Mean token F1 0.500 (95% CI 0.100 to 0.900); 1 of 2 spans matched exactly."
    )
    probability = {"one_minus_brier": 0.9, "mean_abs_error": 0.2}
    assert quality_summary("probability", probability, cases).startswith(
        "1 − Brier 0.900; mean absolute error 0.200"
    )
    assert (
        quality_summary("summarize", {"judge_score_mean": 0.7}, cases)
        == "Judge score averaged 0.700; 1 of 2 passed the judge."
    )
    assert (
        quality_summary("toolcall", {"name_accuracy": 1.0}, cases)
        == "1 of 2 tool calls correct; name accuracy 1.000."
    )


def test_slopes_ignore_one_stalled_request_and_buckets_are_readable() -> None:
    from dgx_lab.run_details import _buckets, _trimmed, slope

    # 200 requests of 2-4 output tokens at ~75 ms per token, one stalled 2-token request at 6.8 s,
    # and one lone 89-token reply.
    steady = [(float(2 + i % 3), 80.0 + 75.0 * (2 + i % 3)) for i in range(200)]
    pairs = steady + [(2.0, 6786.0), (89.0, 6755.0)]
    trimmed = _trimmed(pairs)
    assert len(trimmed) == len(pairs) - 2  # the slowest 1% are dropped
    robust = slope([x for x, _ in trimmed], [y for _, y in trimmed])
    assert robust is not None and abs(robust - 75.0) < 1.0
    assert _trimmed(pairs[:10]) == pairs[:10]  # too few rows to trim

    buckets = _buckets(pairs)
    assert [b["lo"] for b in buckets] == [2.0, 3.0, 4.0]  # the lone 89-token row is not a bucket
    assert all(b["n"] >= 3 for b in buckets)

    spread = [(float(50 + i), 300.0 + i) for i in range(120)]
    bins = _buckets(spread)
    assert 2 <= len(bins) <= 7 and sum(b["n"] for b in bins) == 120
    assert all(b["lo"] <= b["hi"] for b in bins)
