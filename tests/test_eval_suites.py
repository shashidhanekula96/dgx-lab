# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pipeline_helpers import fake_power

from dgx_lab import eval_suites
from dgx_lab.eval_corpus import build_rows
from dgx_lab.jobs import Job, jobs_dir
from dgx_lab.libraries import get_library, library_for_task
from dgx_lab.paths import ensure_data_layout
from dgx_lab.pipeline import (
    AWAITING_JUDGE,
    build_chat_request,
    endpoint_completion,
    rejudge_run,
    run_pipeline,
)
from dgx_lab.rag_metrics import context_precision, fact_f1
from dgx_lab.scoring import aggregate_metrics, mcq_letter, score_case, score_tool
from dgx_lab.tracking import load_cases, read_json, run_dir

# ----- tool calls --------------------------------------------------------------------------------------------------


def test_tool_score_matches_every_call_in_any_order_with_types_coerced() -> None:
    gold = json.dumps(
        [
            {"name": "get_weather", "arguments": {"city": "Paris"}},
            {"name": "get_weather", "arguments": {"city": "Tokyo"}},
        ]
    )
    swapped = '[{"name": "get_weather", "arguments": {"city": "tokyo"}}, {"name": "get_weather", "arguments": {"city": "Paris"}}]'
    assert score_tool(swapped, gold)["exact"] is True
    half = score_tool('[{"name": "get_weather", "arguments": {"city": "Paris"}}]', gold)
    assert half["exact"] is False and half["f1"] == pytest.approx(2 / 3) and half["calls_made"] == 1
    numbers = score_tool(
        '{"name": "set_reminder", "arguments": {"text": "x", "minutes": "5"}}',
        '[{"name": "set_reminder", "arguments": {"text": "x", "minutes": 5}}]',
    )
    assert numbers["exact"] is True


def test_tool_score_partial_arguments_and_required_fields() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "parameters": {"required": ["amount", "from_currency", "to_currency"]},
            },
        }
    ]
    gold = '[{"name": "convert_currency", "arguments": {"amount": 20, "from_currency": "USD", "to_currency": "EUR"}}]'
    wrong = score_tool(
        '[{"name": "convert_currency", "arguments": {"amount": 20, "from_currency": "USD"}}]', gold, tools
    )
    assert wrong["exact"] is False and wrong["name_accuracy"] == 1.0
    assert wrong["arg_accuracy"] == pytest.approx(2 / 3) and wrong["missing_required"] == 1


def test_tool_score_allows_declared_optional_arguments_only() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    gold = '[{"name": "get_weather", "arguments": {"city": "Lima"}}]'
    optional = '[{"name": "get_weather", "arguments": {"city": "Lima", "unit": "celsius"}}]'
    invented = '[{"name": "get_weather", "arguments": {"city": "Lima", "mood": "sunny"}}]'
    assert score_tool(optional, gold, tools)["exact"] is True
    assert score_tool(invented, gold, tools)["exact"] is False
    assert (
        score_tool(optional, gold)["exact"] is False
    )  # without a schema nothing extra is known to be allowed


def test_tool_score_irrelevance_and_backward_compatible_reference() -> None:
    held_back = score_tool("I can't help with that using these tools.", "[]")
    assert (
        held_back["ok"] is True and held_back["abstain_expected"] is True and held_back["format_ok"] is True
    )
    called = score_tool('[{"name": "lookup_order", "arguments": {"order_id": "1"}}]', "[]")
    assert called["ok"] is False and called["f1"] == 0.0
    single = '{"name":"refund_status","arguments":{"order_id":"A17"}}'
    assert score_tool('refund_status(order_id="A17")', single)["exact"] is True
    assert score_tool("not a call", single)["format_ok"] is False


def test_tool_requests_native_and_prompt_mode() -> None:
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {}}}]
    row = {"messages": [{"role": "user", "content": "where is ORD-1"}], "tools": tools}
    prompted = build_chat_request(row, model="m")
    assert "tools" not in prompted and "You can call these functions" in prompted["messages"][0]["content"]
    native = build_chat_request({**row, "tool_mode": "native"}, model="m")
    assert (
        native["tools"] == tools
        and native["tool_choice"] == "auto"
        and native["messages"][0]["role"] == "user"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        call = {
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup_order", "arguments": '{"order_id": "ORD-1"}'},
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": None, "tool_calls": [call]}}], "usage": {}}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = endpoint_completion(
            {**row, "tool_mode": "native"},
            model="m",
            base_url="http://127.0.0.1:8000",
            token="t",
            client=client,
        )
    assert json.loads(out["text"]) == [{"name": "lookup_order", "arguments": {"order_id": "ORD-1"}}]
    assert (
        score_tool(out["text"], '[{"name": "lookup_order", "arguments": {"order_id": "ORD-1"}}]')["exact"]
        is True
    )


def test_tool_set_covers_every_category_and_oracle_scores_perfectly() -> None:
    rows = [row for split in build_rows("tool-calls-v2").values() for row in split]
    assert {row["fields"]["category"] for row in rows} == {"simple", "multiple", "parallel", "irrelevance"}
    library = library_for_task("toolcall")
    cases = [
        {
            "id": row["id"],
            "latency_ms": 1.0,
            "slice": row["fields"]["category"],
            **score_case("toolcall", row["reference"], row),
        }
        for row in rows
    ]
    metrics = aggregate_metrics(cases, library)
    assert metrics["exact_match"] == 1.0 and metrics["irrelevance_accuracy"] == 1.0
    assert {item["name"] for item in metrics["by_slice"]} == {"simple", "multiple", "parallel", "irrelevance"}


# ----- expertise ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,letter",
    [
        ("B", "B"),
        ("(C)", "C"),
        ("The answer is D.", "D"),
        ("Answer: a", "A"),
        ("<think>maybe A</think>C", "C"),
        ("none", None),
    ],
)
def test_mcq_letter(text: str, letter: str | None) -> None:
    assert mcq_letter(text) == letter


def test_expert_scores_by_domain() -> None:
    rows = [row for split in build_rows("expert-sample").values() for row in split]
    cases = []
    for index, row in enumerate(rows):
        answer = row["reference"] if index % 2 == 0 else "Z"
        cases.append(
            {
                "id": row["id"],
                "latency_ms": 1.0,
                "slice": row["fields"]["domain"],
                **score_case("expert", answer, row),
            }
        )
    metrics = aggregate_metrics(cases, library_for_task("expert"))
    assert 0.0 < metrics["accuracy"] < 1.0
    assert sum(item["n"] for item in metrics["by_slice"]) == len(rows)
    assert len(metrics["by_slice"]) == 6


# ----- judge-scored kinds ------------------------------------------------------------------------------------------


def test_rag_metric_math() -> None:
    assert context_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision([False, True]) == pytest.approx(0.5)
    assert context_precision([False, False]) == 0.0
    assert fact_f1(1, 0, 1) == pytest.approx(2 / 3)


def _scripted_judge(content: str, **_kwargs: Any) -> str:
    if content.startswith("Break the answer"):
        return '{"claims": ["claim one", "claim two"]}'
    if content.startswith("Decide whether each claim"):
        return '{"verdicts": [{"claim": 1, "supported": true, "context": 2}, {"claim": 2, "supported": false, "context": null}]}'
    if content.startswith("You are grading whether an answer addresses"):
        return '{"score": 5, "reason": "direct"}'
    if content.startswith("For each numbered context"):
        return '{"useful": [false, true, false]}'
    if content.startswith("Split the reference answer"):
        return '{"statements": [{"text": "a", "attributed": true}, {"text": "b", "attributed": true}]}'
    if content.startswith("Compare the answer with the reference"):
        return '{"matched": ["a"], "extra": [], "missing": ["b"]}'
    if "Score the response from 1" in content:
        # Every criterion the row listed scores 4, except the first, which the judge forgets (counted as 1).
        listed = [
            line[2:] for line in content.split("on each criterion:")[1].splitlines() if line.startswith("- ")
        ]
        return json.dumps({"scores": {name: 4 for name in listed[1:]}, "reasons": {listed[1]: "one slip"}})
    if content.startswith("Two responses answer"):
        return '{"winner": "A", "reason": "first is better"}'
    raise AssertionError(content[:60])


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = ensure_data_layout(tmp_path / "lab")
    monkeypatch.setenv("DGX_LAB_ROOT", str(root))
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "t")
    fake_power(monkeypatch)
    monkeypatch.setattr("dgx_lab.pipeline._assert_served", lambda *args, **kwargs: None)
    monkeypatch.setattr("dgx_lab.judge.complete", _scripted_judge)
    monkeypatch.setattr("dgx_lab.judging.httpx.Client", lambda **kwargs: None)
    return root


def _close_none(monkeypatch: pytest.MonkeyPatch) -> None:
    class Dummy:
        def close(self) -> None:
            return None

    monkeypatch.setattr("dgx_lab.judging.httpx.Client", lambda **kwargs: Dummy())


def test_deferred_rag_run_waits_then_rejudge_scores_it(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _close_none(monkeypatch)
    result = run_pipeline(
        model_id="qwen3-8b",
        dataset_id="rag-sample",
        runner="oracle",
        limit=4,
        root=lab,
        judge_model="judge-m",
        defer_judge=True,
    )
    assert result["status"] == AWAITING_JUDGE and result["kpi"]["pending"] is True
    assert result["metrics"]["primary_value"] is None
    dest = run_dir(result["run_id"], lab)
    assert read_json(dest / "meta.json")["status"] == AWAITING_JUDGE

    judged = rejudge_run(result["run_id"], judge_model="judge-m", root=lab)
    metrics = judged["metrics"]
    assert metrics["faithfulness"] == pytest.approx(0.5)
    assert metrics["answer_relevancy"] == pytest.approx(1.0)
    assert metrics["context_precision"] == pytest.approx(0.5)
    assert metrics["context_recall"] == pytest.approx(1.0)
    assert metrics["answer_correctness"] == pytest.approx(2 / 3)
    assert metrics["primary_value"] == pytest.approx(0.5) and metrics["model_id"] == "qwen3-8b"
    assert judged["status"] == "failed_kpi"  # faithfulness 0.5 is under the 0.8 gate
    meta = read_json(dest / "meta.json")
    assert (
        meta["status"] == "failed_kpi"
        and meta["judge_model"] == "judge-m"
        and "rag-verify" in meta["judge_rubrics"]
    )
    case = load_cases(dest)[0]
    assert case["claims"][0] == {"text": "claim one", "supported": True, "context": 2}


def test_generation_criteria_and_pairwise(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _close_none(monkeypatch)
    result = run_pipeline(
        model_id="qwen3-8b",
        dataset_id="writing-tasks",
        runner="oracle",
        limit=3,
        root=lab,
        judge_model="judge-m",
        defer_judge=True,
    )
    judged = rejudge_run(result["run_id"], judge_model="judge-m", root=lab)
    metrics = judged["metrics"]
    # Three criteria per row: one forgotten (0.0) and two at 4 of 5 (0.75 each).
    assert metrics["rubric_mean"] == pytest.approx(0.5)
    assert metrics["judge_format_rate"] == 0.0  # a forgotten criterion makes the reply incomplete
    # The scripted judge always says "A": the candidate wins when shown first, loses when shown second.
    assert metrics["win_rate"] == pytest.approx(0.5)
    case = load_cases(run_dir(result["run_id"], lab))[0]
    assert len(case["pairwise_verdicts"]) == 2 and set(case["criteria_scores"].values()) == {0.0, 0.75}


def test_deferred_judge_needs_a_judge_model(lab: Path) -> None:
    with pytest.raises(ValueError, match="needs judge_model"):
        run_pipeline(
            model_id="qwen3-8b", dataset_id="rag-sample", runner="oracle", limit=2, root=lab, defer_judge=True
        )


def test_rejudge_refuses_a_run_without_a_judge_pass(lab: Path) -> None:
    result = run_pipeline(model_id="qwen3-8b", dataset_id="expert-sample", runner="oracle", root=lab)
    assert result["metrics"]["accuracy"] == 1.0 and result["metrics"]["by_slice"]
    with pytest.raises(ValueError, match="no judge pass"):
        rejudge_run(result["run_id"], judge_model="judge-m", root=lab)


# ----- suite orchestration -----------------------------------------------------------------------------------------

_CARDS = {
    name: {
        "id": name,
        "installed": True,
        "engine": "vllm",
        "attachable": True,
        "served_name": f"{name}-served",
        "tool_calling": "prompt",
    }
    for name in ("cand-a", "cand-b", "judge-m")
}


@pytest.fixture
def suite_lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[str], list[dict[str, Any]]]:
    root = ensure_data_layout(tmp_path / "lab")
    monkeypatch.setenv("DGX_LAB_ROOT", str(root))
    monkeypatch.setattr(eval_suites, "model_by_id", lambda model_id, lab_root=None: _CARDS[model_id])
    from dgx_lab import model_server

    served: dict[str, Any] = {"model_id": "cand-b"}
    swaps: list[str] = []

    def swap(model_id: str, job: Any) -> None:
        swaps.append(model_id)
        served["model_id"] = model_id

    monkeypatch.setattr(model_server, "swap_model", swap)
    monkeypatch.setattr(
        model_server, "model_server_status", lambda: {"serving": True, "model_id": served["model_id"]}
    )
    calls: list[dict[str, Any]] = []

    def fake_run(**kwargs: Any) -> dict[str, Any]:
        calls.append({"kind": "run", "served": served["model_id"], **kwargs})
        status = AWAITING_JUDGE if kwargs["defer_judge"] else "passed"
        return {
            "run_id": f"run-{kwargs['model_id']}-{kwargs['dataset_id']}",
            "status": status,
            "metrics": {"primary": "faithfulness", "primary_value": None},
            "kpi": {"ok": None},
        }

    def fake_rejudge(run_id: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"kind": "judge", "served": served["model_id"], "run_id": run_id, **kwargs})
        return {
            "run_id": run_id,
            "status": "passed",
            "kpi": {"ok": True},
            "metrics": {"primary": "faithfulness", "primary_value": 0.9, "faithfulness": 0.9},
        }

    monkeypatch.setattr(eval_suites, "run_pipeline", fake_run)
    monkeypatch.setattr(eval_suites, "rejudge_run", fake_rejudge)
    return root, swaps, calls


def _job(root: Path) -> Job:
    return Job("20261014T000000-suite-abc123", "eval-suite", "pipeline", {}, jobs_dir(root))


def test_suite_serves_each_candidate_once_then_the_judge_once(
    suite_lab: tuple[Path, list[str], list[dict[str, Any]]],
) -> None:
    root, swaps, calls = suite_lab
    config = {
        "kind": "rag",
        "dataset_ids": ["rag-sample"],
        "models": ["cand-a", "cand-b"],
        "judge_model": "judge-m",
        "limit": 5,
    }
    record = eval_suites.run_suite(_job(root), config, root)
    assert record["status"] == "succeeded"
    # cand-b was already serving, so it goes first and costs no swap.
    assert swaps == ["cand-a", "judge-m"]
    runs = [call for call in calls if call["kind"] == "run"]
    assert [call["served"] for call in runs] == ["cand-b", "cand-a"]
    assert all(call["defer_judge"] and call["judge_model"] == "judge-m-served" for call in runs)
    judged = [call for call in calls if call["kind"] == "judge"]
    assert {call["served"] for call in judged} == {"judge-m"} and len(judged) == 2
    assert all(
        cell["status"] == "passed" and cell["metrics"]["faithfulness"] == 0.9 for cell in record["runs"]
    )
    saved = eval_suites.get_suite(record["id"], root)
    assert saved["progress"]["phase"] == "complete"
    assert eval_suites.list_suites(root)[0]["runs"][0]["run_id"].startswith("run-")


def test_suite_without_judge_skips_the_judge_phase(
    suite_lab: tuple[Path, list[str], list[dict[str, Any]]],
) -> None:
    root, swaps, calls = suite_lab
    record = eval_suites.run_suite(
        _job(root),
        {"kind": "tools", "dataset_ids": ["tool-calls-v2"], "models": ["cand-b"], "judge_model": "judge-m"},
        root,
    )
    assert record["config"]["judge_model"] is None and swaps == []
    assert [call["kind"] for call in calls] == ["run"] and not calls[0]["defer_judge"]
    assert any("tools are described in the prompt" in warning for warning in record["warnings"])


def test_plan_validates_kind_datasets_and_judge(
    suite_lab: tuple[Path, list[str], list[dict[str, Any]]],
) -> None:
    root, _, _ = suite_lab
    with pytest.raises(ValueError, match="kind must be"):
        eval_suites.plan_suite({"kind": "nope", "dataset_ids": ["rag-sample"], "models": ["cand-a"]}, root)
    with pytest.raises(ValueError, match="suites take rag"):
        eval_suites.plan_suite({"kind": "rag", "dataset_ids": ["tool-calls-v2"], "models": ["cand-a"]}, root)
    with pytest.raises(ValueError, match="choose one"):
        eval_suites.plan_suite({"kind": "rag", "dataset_ids": ["rag-sample"], "models": ["cand-a"]}, root)
    plan = eval_suites.plan_suite(
        {
            "kind": "rag",
            "dataset_ids": ["rag-sample"],
            "models": ["cand-a", "judge-m"],
            "judge_model": "judge-m",
            "limit": 10,
        },
        root,
    )
    # cand-b is serving: load cand-a, then judge-m answers last and judges with no further swap.
    assert plan["needs_judge"] and plan["estimate"] == {
        "cells": 2,
        "model_swaps": 2,
        "candidate_calls": 20,
        "judge_rows": 20,
    }
    assert any("both a candidate and the judge" in warning for warning in plan["warnings"])


def test_serving_order_puts_the_served_model_first_and_the_judge_last() -> None:
    assert eval_suites.serving_order(["a", "j", "b"], "j", "b") == ["b", "a", "j"]
    assert eval_suites.serving_order(["a", "b"], None, None) == ["a", "b"]


def test_kinds_registry_reports_judge_needs() -> None:
    kinds = {kind["id"]: kind for kind in eval_suites.list_kinds()}
    assert set(kinds) == {
        "classify",
        "extract",
        "instruct",
        "probability",
        "tools",
        "rag",
        "generation",
        "expertise",
    }
    assert not kinds["classify"]["needs_judge"] and kinds["classify"]["library_id"] == "label-exact"
    assert kinds["rag"]["needs_judge"] and kinds["generation"]["needs_judge"]
    assert not kinds["tools"]["needs_judge"] and not kinds["expertise"]["needs_judge"]
    assert get_library(kinds["rag"]["library_id"])["judge_mode"] == "rag"


def test_evals_routes(suite_lab: tuple[Path, list[str], list[dict[str, Any]]]) -> None:
    from fastapi.testclient import TestClient

    from dgx_lab.api.app import app

    client = TestClient(app)
    assert {kind["id"] for kind in client.get("/api/evals/kinds").json()} == {
        "classify",
        "extract",
        "instruct",
        "probability",
        "tools",
        "rag",
        "generation",
        "expertise",
    }
    plan = client.post(
        "/api/evals/suites/plan",
        json={"kind": "tools", "dataset_ids": ["tool-calls-v2"], "models": ["cand-a"]},
    )
    assert plan.status_code == 200 and plan.json()["needs_judge"] is False
    bad = client.post(
        "/api/evals/suites/plan", json={"kind": "rag", "dataset_ids": ["rag-sample"], "models": ["cand-a"]}
    )
    assert bad.status_code == 400
    assert client.get("/api/evals/suites").json() == []
    assert client.get("/api/evals/suites/missing-suite").status_code == 404


def test_a_just_submitted_suite_reads_as_queued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = ensure_data_layout(tmp_path / "lab")
    params = {
        "name": "Fresh",
        "kind": "rag",
        "models": ["a", "b"],
        "dataset_ids": ["rag-sample"],
        "judge_model": "j",
    }
    monkeypatch.setattr(
        eval_suites,
        "get_job",
        lambda suite_id, root=None: {
            "id": suite_id,
            "kind": "eval-suite",
            "status": "queued",
            "created_at": "2026-10-14T00:00:00+00:00",
            "params": params,
        },
    )
    suite = eval_suites.get_suite("20261014T000000-suite-fresh0", root)
    assert suite["status"] == "running" and suite["name"] == "Fresh"
    assert [cell["status"] for cell in suite["runs"]] == ["queued", "queued"]
    monkeypatch.setattr(
        eval_suites, "get_job", lambda suite_id, root=None: (_ for _ in ()).throw(FileNotFoundError(suite_id))
    )
    with pytest.raises(FileNotFoundError):
        eval_suites.get_suite("20261014T000000-suite-none00", root)
