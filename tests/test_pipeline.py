# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Corpus conversion and pipeline scoring."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import echo_predictor, fake_power, make_dataset

from dgx_lab.api.app import create_app
from dgx_lab.checks import check_dataset
from dgx_lab.corpus import (
    CorpusSpec,
    SplitSlice,
    build_corpus,
    dataset_dir,
    split_path,
    to_record,
    write_split,
)
from dgx_lab.libraries import get_library
from dgx_lab.matrix import kpi_matrix
from dgx_lab.paths import ensure_data_layout
from dgx_lab.pipeline import (
    PipelineBusy,
    PipelineStopped,
    _assert_served,
    _score_decision,
    choice_options,
    decision_text,
    pipeline_lock,
    pipeline_progress,
    predict,
    request_stop,
    resolve_runner,
    run_pipeline,
    score_pair,
    strip_think,
    write_progress,
)
from dgx_lab.prompts import get_prompt, prompt_sha
from dgx_lab.scoring import aggregate_metrics
from dgx_lab.tracking import compare_runs, load_cases, load_run, read_json, run_dir


def _catalog_ag_news(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The live catalog dropped the tiny AG News fixture. Point this test at one."""
    config = tmp_path / "dataset-configs"
    config.mkdir(parents=True, exist_ok=True)
    (config / "ag-news.yaml").write_text(
        "id: ag-news\nname: AG News\ntask: categorize\nlocal_dir: ag-news\nlicense: unspecified-public\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)


def test_score_summary_and_label() -> None:
    summary = score_pair("summarize", "the lab gate passed", "the lab gate passed")
    assert summary["ok"] is True
    assert summary["f1"] == 1.0
    label = score_pair("categorize", "Sports", "Business")
    assert label["ok"] is False
    assert label["exact"] is False


def test_reference_choice_adapter_maps_decision_to_original_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = tmp_path / "datasets" / "matrix-demo" / "train.jsonl"
    train.parent.mkdir(parents=True)
    train.write_text(
        "".join(
            json.dumps({"reference": answer}) + "\n"
            for answer in ("distractor one", "gold answer", "distractor two")
        ),
        encoding="utf-8",
    )

    class FakeChoiceAgent:
        def predict(self, _state: str, questions: dict) -> dict:
            instructions = questions["lab"]["instructions"]
            chosen = next(line[0] for line in instructions.splitlines() if ") gold answer" in line)
            return {"answers": {"lab": {"type": "choice", "choice": chosen}}}

    monkeypatch.setattr("dgx_lab.pipeline._cached_laya", lambda *_args: FakeChoiceAgent())
    scored = _score_decision(
        {"id": "laya", "engine": "laya", "installed": True, "local_dir": "unused"},
        [{"id": "matrix-demo-gold-0", "reference": "gold answer", "messages": [{"content": "Question"}]}],
        task="extract",
        dataset_id="matrix-demo",
        lab=tmp_path,
        decider=None,
        base_url="http://127.0.0.1:8000",
        token="",
        decision_adapter="reference-choice",
    )
    assert scored[0][0] == "gold answer"


def test_build_corpus_from_injected_rows(tmp_path: Path) -> None:
    spec = CorpusSpec(
        id="samsum",
        name="SAMSum",
        task="summarize",
        hf_dataset="knkarthick/samsum",
        hf_config="default",
        license="cc-by-nc-4.0",
        slices=(SplitSlice("gold", "validation", 0, 2), SplitSlice("train", "train", 0, 2)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [
                {"dialogue": "A: hi\nB: hello", "summary": "They greeted each other."},
                {"dialogue": "A: status?\nB: green", "summary": "Status is green."},
            ]
        return [{"dialogue": "A: disk free\nB: lots", "summary": "Plenty of disk is free."}]

    manifest = build_corpus(spec, root=tmp_path, fetch=fetch)
    assert manifest["counts"]["gold"] == 1
    assert manifest["counts"]["train"] == 2
    record = to_record(spec, {"dialogue": "A: hi", "summary": "Hi."}, "gold", 0)
    assert "Summarize" in record["messages"][0]["content"]


def test_pipeline_oracle_beats_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(
            SplitSlice("train", "train", 0, 4),
            SplitSlice("gold", "test", 0, 4),
        ),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [{"text": "markets rally", "label": 2}] * 4
        return [
            {"text": "team wins", "label": 1},
            {"text": "stocks fall", "label": 2},
            {"text": "chip launch", "label": 3},
            {"text": "election", "label": 0},
        ]

    build_corpus(spec, root=tmp_path, fetch=fetch)
    oracle = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", root=tmp_path
    )
    baseline = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="baseline", root=tmp_path
    )
    assert oracle["metrics"]["success_rate"] == 1.0
    assert oracle["metrics"]["accuracy"] == 1.0
    assert oracle["status"] == "passed"
    assert "tokens_per_second" not in oracle["metrics"]
    assert oracle["metrics"]["interval"]["low"] == 1.0
    assert baseline["metrics"]["success_rate"] < oracle["metrics"]["success_rate"]
    cases = load_cases(run_dir(oracle["run_id"], tmp_path))
    assert cases[0]["prompt"]
    rebuilt = aggregate_metrics(cases, get_library("label-exact"))
    for key in (
        "success_rate",
        "accuracy",
        "macro_f1",
        "exact_match",
        "mean_f1",
        "confusion",
        "interval",
        "slices",
    ):
        assert rebuilt[key] == oracle["metrics"][key]
    diff = compare_runs(oracle["run_id"], baseline["run_id"], root=tmp_path)
    assert diff["comparable"] is True
    assert diff["paired"]["shared"] == 4
    assert "success_rate" in diff["metrics_diff"]

    gold = split_path("ag-news", "gold", tmp_path)
    gold.write_text(gold.read_text(encoding="utf-8").replace("Sports", "Sportz", 1), encoding="utf-8")
    shifted = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", root=tmp_path
    )
    mismatched = compare_runs(oracle["run_id"], shifted["run_id"], root=tmp_path)
    assert mismatched["comparable"] is False
    assert "file hash" in mismatched["compare_reason"]


def test_library_mismatch_and_split_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 1), SplitSlice("gold", "test", 0, 1)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length, hf_split
        return [{"text": "markets rally", "label": 2}]

    build_corpus(spec, root=tmp_path, fetch=fetch)
    with pytest.raises(ValueError, match="does not score"):
        run_pipeline(
            model_id="qwen3-8b",
            dataset_id="ag-news",
            split="gold",
            runner="oracle",
            library_id="token-overlap",
            root=tmp_path,
        )

    shared = {
        "id": "same-id",
        "task": "categorize",
        "reference": "Business",
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly one label from: World, Sports, Business, Sci/Tech.",
            }
        ],
    }
    dest = dataset_dir("ag-news", tmp_path)
    write_split(dest / "train.jsonl", [dict(shared, split="train")])
    write_split(dest / "gold.jsonl", [dict(shared, split="gold")])
    report = check_dataset("ag-news", tmp_path)
    assert report["ok"] is False
    assert any(check["name"] == "split_leakage" and not check["ok"] for check in report["checks"])
    with pytest.raises(ValueError, match="split_leakage"):
        run_pipeline(model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", root=tmp_path)


def test_decision_text_and_think_strip() -> None:
    assert decision_text("categorize", {"choice": "Sports"}) == "Sports"
    assert decision_text("probability", {"noul": 0.25}) == "0.250"
    prompt = "Reply with exactly one label from: World, Sports, Business, Sci/Tech.\n\ntext"
    assert choice_options(prompt) == ["World", "Sports", "Business", "Sci/Tech"]
    assert strip_think("<think>hidden</think>\nSports") == "Sports"
    assert strip_think("reasoning with no opening tag </think>\n[]") == "[]"
    assert strip_think("no reasoning at all") == "no reasoning at all"
    for phrase in (
        "exactly one category from",
        "exactly one intent label from",
        "exactly one sentiment label from",
    ):
        assert choice_options(f"Reply with {phrase}: a_b, c.\n\ntext") == ["a_b", "c"]


def test_attach_runner_from_model_type() -> None:
    laya = {"id": "laya", "engine": "laya", "attachable": True}
    chat = {"id": "qwen3-8b", "engine": "vllm", "attachable": True}
    jev = {"id": "jev-9b", "engine": "jev", "attachable": True}
    assert resolve_runner(laya, None) == "decision"
    assert resolve_runner(chat, None) == "endpoint"
    assert resolve_runner(chat, "baseline") == "baseline"
    assert resolve_runner(jev, None) == "decision"
    with pytest.raises(ValueError, match="attaches decision"):
        resolve_runner(laya, "endpoint")


def test_decision_run_uses_label_and_stays_comparable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 1), SplitSlice("gold", "test", 0, 2)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [{"text": "markets rally", "label": 2}]
        return [{"text": "team wins", "label": 1}, {"text": "stocks fall", "label": 2}]

    build_corpus(spec, root=tmp_path, fetch=fetch)
    laya = run_pipeline(
        model_id="laya",
        dataset_id="ag-news",
        split="gold",
        runner=None,
        root=tmp_path,
        decider=lambda row: str(row.get("reference") or ""),
    )
    qwen = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", root=tmp_path
    )
    assert laya["metrics"]["runner"] == "decision"
    assert laya["metrics"]["alignment"] == "rlcd"
    assert laya["metrics"]["success_rate"] == 1.0
    diff = compare_runs(laya["run_id"], qwen["run_id"], root=tmp_path)
    assert diff["comparable"] is True
    assert diff["metrics_diff"]["alignment"]["left"] == "rlcd"
    assert diff["metrics_diff"]["alignment"]["right"] == "hybrid"


def test_row_limit_blocks_a_mismatched_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 2), SplitSlice("gold", "test", 0, 2)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [{"text": "markets rally", "label": 2}, {"text": "stocks fall", "label": 2}]
        return [{"text": "team wins", "label": 1}, {"text": "election", "label": 0}]

    build_corpus(spec, root=tmp_path, fetch=fetch)
    capped = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", limit=1, root=tmp_path
    )
    assert capped["metrics"]["n"] == 1
    assert capped["metrics"]["row_limit"] == 1
    whole = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", limit=2, root=tmp_path
    )
    assert whole["metrics"]["row_limit"] is None
    full = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="baseline", root=tmp_path
    )
    assert compare_runs(whole["run_id"], full["run_id"], root=tmp_path)["comparable"] is True
    mismatched = compare_runs(capped["run_id"], full["run_id"], root=tmp_path)
    assert mismatched["comparable"] is False
    assert "row limit" in mismatched["compare_reason"]
    peer = run_pipeline(
        model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="baseline", limit=1, root=tmp_path
    )
    matched = compare_runs(capped["run_id"], peer["run_id"], root=tmp_path)
    assert matched["comparable"] is True
    assert matched["paired"]["shared"] == 1
    assert matched["paired"]["left_only"]
    assert matched["paired"]["left_only"][0]["id"]
    assert matched["paired"]["left_only"][0]["prompt"]
    assert pipeline_progress(tmp_path)["active"] is False
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        run_pipeline(
            model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", limit=0, root=tmp_path
        )


def test_pipeline_lock_rejects_a_second_run(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    with pipeline_lock(lab):
        with pytest.raises(PipelineBusy, match="already in progress"):
            run_pipeline(model_id="qwen3-8b", dataset_id="ag-news", split="gold", runner="oracle", root=lab)


def test_endpoint_requires_served_name(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def get(self, url: str, headers: dict[str, str] | None = None) -> object:
            del url, headers

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return {"data": [{"id": "qwen3-8b"}]}

            return Response()

    monkeypatch.setattr("dgx_lab.pipeline.httpx.Client", Client)
    _assert_served("http://127.0.0.1:8000", "token", "qwen3-8b")
    with pytest.raises(ValueError, match="deepseek-r1-qwen-7b is not being served"):
        _assert_served("http://127.0.0.1:8000", "token", "deepseek-r1-qwen-7b")


def test_predict_reuses_client_and_sends_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    posts: list[dict] = []

    class Client:
        def post(self, url: str, headers: dict[str, str] | None = None, json: dict | None = None) -> object:
            del url, headers
            posts.append(json or {})

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return {
                        "choices": [{"message": {"content": "east"}}],
                        "usage": {"completion_tokens": 1, "prompt_tokens": 12},
                    }

            return Response()

    def boom(*args: object, **kwargs: object) -> Client:
        raise AssertionError("predict should reuse the passed client")

    monkeypatch.setattr("dgx_lab.pipeline.httpx.Client", boom)
    client = Client()
    text, _latency, tokens, prompt_tokens = predict(
        "endpoint",
        {"messages": [{"role": "user", "content": "move"}]},
        dataset_id="courier",
        model="qwen3-8b",
        root=None,
        base_url="http://127.0.0.1:8000",
        token="token",
        max_tokens=8,
        strip_reasoning=True,
        client=client,  # type: ignore[arg-type]
        stop=["\n"],
        disable_thinking=True,
        generation={"temperature": 0.7, "top_p": 0.8, "max_tokens": 44, "frequency_penalty": 0.2},
        system_prompt="Be concise",
    )
    assert text == "east"
    assert tokens == 1
    assert prompt_tokens == 12
    assert posts[0]["stop"] == ["\n"]
    assert posts[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert posts[0]["max_tokens"] == 44
    assert posts[0]["temperature"] == 0.7
    assert posts[0]["top_p"] == 0.8
    assert posts[0]["frequency_penalty"] == 0.2
    assert posts[0]["messages"][0] == {"role": "system", "content": "Be concise"}
    assert posts[0]["messages"][1] == {"role": "user", "content": "move"}


def test_predict_strips_reasoning_block(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def post(self, url: str, headers: dict[str, str] | None = None, json: dict | None = None) -> object:
            del url, headers
            assert json is not None
            assert json["max_tokens"] == 1024
            assert json["model"] == "deepseek-r1-qwen-7b"

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return {
                        "choices": [{"message": {"content": "<think>hidden</think>\nSports"}}],
                        "usage": {"completion_tokens": 9, "prompt_tokens": 4},
                    }

            return Response()

    monkeypatch.setattr("dgx_lab.pipeline.httpx.Client", Client)
    text, _latency, tokens, prompt_tokens = predict(
        "endpoint",
        {"messages": [{"role": "user", "content": "label"}]},
        dataset_id="ag-news",
        model="deepseek-r1-qwen-7b",
        root=None,
        base_url="http://127.0.0.1:8000",
        token="token",
        max_tokens=1024,
        strip_reasoning=True,
    )
    assert text == "Sports"
    assert tokens == 9
    assert prompt_tokens == 4


def test_endpoint_run_attaches_chat_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 1), SplitSlice("gold", "test", 0, 1)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length, hf_split
        return [{"text": "markets rally", "label": 2}]

    build_corpus(spec, root=tmp_path, fetch=fetch)
    monkeypatch.setattr("dgx_lab.pipeline._assert_served", lambda *args, **kwargs: None)

    def fake_predict(runner: str, row: dict, **kwargs: object) -> tuple[str, float, int, int]:
        assert runner == "endpoint"
        assert kwargs["model"] == "qwen3-8b"
        assert kwargs["max_tokens"] == 1024
        assert kwargs["strip_reasoning"] is True
        assert kwargs["generation"] == {"temperature": 0.4, "max_tokens": 32}
        assert kwargs["system_prompt"] == "Use one label"
        return str(row.get("reference") or ""), 3.0, 2, 5

    scored = run_pipeline(
        model_id="qwen3-8b",
        dataset_id="ag-news",
        split="gold",
        root=tmp_path,
        predictor=fake_predict,
        generation={"temperature": 0.4, "max_tokens": 32},
        system_prompt="Use one label",
    )
    assert scored["metrics"]["runner"] == "endpoint"
    assert scored["metrics"]["alignment"] == "hybrid"
    assert scored["metrics"]["engine"] == "vllm"
    assert scored["metrics"]["success_rate"] == 1.0
    stored = load_cases(run_dir(scored["run_id"], tmp_path))
    assert stored[0]["prompt_tokens"] == 5
    assert stored[0]["completion_tokens"] == 2
    frozen = load_run(scored["run_id"], tmp_path)
    assert frozen["config"]["generation"] == {
        "temperature": 0.4,
        "max_tokens": 32,
        "system_prompt": "Use one label",
    }
    assert frozen["meta"]["generation"] == frozen["config"]["generation"]


def test_progress_is_idle_without_a_live_lock(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    write_progress(
        lab,
        {
            "done": 10,
            "total": 100,
            "model_id": "laya",
            "dataset_id": "bitext-category",
            "split": "gold",
            "runner": "decision",
        },
    )
    idle = pipeline_progress(tmp_path)
    assert idle["active"] is False
    assert idle["phase"] == "idle"
    time.sleep(0.05)
    lock = lab / "records" / "pipeline.lock"
    lock.write_text(f"{os.getpid()}\n", encoding="utf-8")
    starting = pipeline_progress(tmp_path)
    # The file was written before the lock, so it still counts as the live score.
    assert starting["active"] is True
    assert starting["phase"] == "scoring"
    assert starting["done"] == 10
    assert starting["total"] == 100
    assert starting["model_id"] == "laya"
    assert starting["dataset_id"] == "bitext-category"
    assert starting["elapsed_s"] >= 0
    assert starting["cases_per_s"] is not None
    (lab / "records" / "pipeline.progress.json").unlink()
    waiting = pipeline_progress(tmp_path)
    assert waiting["phase"] == "starting"
    assert waiting["active"] is True
    lock.unlink()
    assert pipeline_progress(tmp_path)["phase"] == "idle"


def test_lock_note_names_the_run_before_the_first_case(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    with pipeline_lock(
        lab,
        note={
            "model_id": "laya",
            "dataset_id": "bitext-category",
            "split": "gold",
            "runner": "decision",
            "row_limit": None,
        },
    ):
        view = pipeline_progress(tmp_path)
    assert view["active"] is True
    assert view["phase"] == "starting"
    assert view["model_id"] == "laya"
    assert view["dataset_id"] == "bitext-category"
    assert view["runner"] == "decision"
    assert view["pid"] == os.getpid()
    assert pipeline_progress(tmp_path)["active"] is False


def test_cancel_stops_before_a_run_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    _catalog_ag_news(tmp_path, monkeypatch)
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 1), SplitSlice("gold", "test", 0, 2)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [{"text": "markets rally", "label": 2}]
        return [{"text": "team wins", "label": 1}, {"text": "stocks fall", "label": 2}]

    build_corpus(spec, root=tmp_path, fetch=fetch)

    def decider(row: dict) -> str:
        (tmp_path / "records" / "pipeline.cancel").write_text("stop\n", encoding="utf-8")
        return str(row.get("reference") or "")

    with pytest.raises(PipelineStopped, match="stopped"):
        run_pipeline(model_id="laya", dataset_id="ag-news", split="gold", root=tmp_path, decider=decider)
    assert pipeline_progress(tmp_path)["active"] is False


def test_stop_signals_a_run_in_another_process(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        lock = lab / "records" / "pipeline.lock"
        lock.write_text(f"{proc.pid}\n", encoding="utf-8")
        view = request_stop(tmp_path)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
    assert view["signaled"] is True
    assert view["active"] is False
    assert not lock.exists()


def _wait_job(client: Any, job: dict[str, Any]) -> dict[str, Any]:
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["status"] not in {"queued", "running"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job['id']} did not finish")


def test_async_run_route_holds_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_dataset(tmp_path, monkeypatch)
    fake_power(monkeypatch)
    client = TestClient(create_app(serve_frontend=False))
    body = {"model_id": "qwen3-8b", "dataset_id": "tickets", "runner": "oracle"}
    assert client.post("/api/pipeline/run", json={**body, "dataset_id": "nope"}).status_code == 400
    assert client.post("/api/pipeline/run", json={**body, "model_id": "nope"}).status_code == 400
    assert client.post("/api/pipeline/run", json={**body, "split": "dev"}).status_code == 400
    started = client.post("/api/pipeline/run", json=body)
    assert started.status_code == 200
    assert started.json()["kind"] == "pipeline-run" and started.json()["resource"] == "pipeline"
    job = _wait_job(client, started.json())
    assert job["status"] == "succeeded", job
    assert job["result"]["status"] == "passed"
    assert job["result"]["metrics"]["accuracy"] == 1.0
    assert job["progress"]["done"] == job["progress"]["total"] == 3
    assert client.get(f"/api/runs/{job['result']['run_id']}/report").status_code == 200


def test_serving_busy_refuses_a_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_dataset(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "dgx_lab.model_server.serving_busy", lambda: "the model server is switching to qwen3-8b (job j1)"
    )
    with pytest.raises(PipelineBusy, match="switching to qwen3-8b"):
        run_pipeline(model_id="qwen3-8b", dataset_id="tickets", runner="oracle", root=lab)
    client = TestClient(create_app(serve_frontend=False))
    started = client.post(
        "/api/pipeline/run", json={"model_id": "qwen3-8b", "dataset_id": "tickets", "runner": "oracle"}
    )
    job = _wait_job(client, started.json())
    assert job["status"] == "failed"
    assert "PipelineBusy" in job["error"] and "switching to qwen3-8b" in job["error"]


def test_concurrent_cli_run_fails_the_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_dataset(tmp_path, monkeypatch)
    (lab / "records").mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["sleep", "30"])
    try:
        (lab / "records" / "pipeline.lock").write_text(json.dumps({"pid": proc.pid}) + "\n", encoding="utf-8")
        client = TestClient(create_app(serve_frontend=False))
        started = client.post(
            "/api/pipeline/run", json={"model_id": "qwen3-8b", "dataset_id": "tickets", "runner": "oracle"}
        )
        job = _wait_job(client, started.json())
    finally:
        proc.kill()
        proc.wait(timeout=3)
    assert job["status"] == "failed"
    assert "already in progress" in job["error"]


def test_provenance_energy_and_prompt_in_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_dataset(tmp_path, monkeypatch, fields=False)
    fake_power(monkeypatch, watts=100.0, mem_mib=4096.0)
    monkeypatch.setattr(
        "dgx_lab.model_server.lab_provenance",
        lambda model_id: {"model_revision": "a" * 40, "vllm_image": "vllm@sha256:x", "git_commit": "b" * 40},
    )
    (lab / "serving.json").write_text(json.dumps({"model_id": "qwen3-8b", "load_s": 42.0}), encoding="utf-8")
    _, predictor = echo_predictor(tokens=100)
    result = run_pipeline(
        model_id="qwen3-8b", dataset_id="tickets", root=lab, predictor=predictor, prompt_id="categorize-terse"
    )
    dest = run_dir(result["run_id"], lab)
    meta = read_json(dest / "meta.json")
    assert meta["model_revision"] == "a" * 40
    assert meta["vllm_image"] == "vllm@sha256:x"
    assert meta["git_commit"] == "b" * 40
    assert meta["load_s"] == 42.0
    assert meta["prompt_id"] == "categorize-terse"
    assert meta["prompt_sha"] == prompt_sha(get_prompt("categorize-terse"))
    assert meta["energy_j"] == 100.0
    assert meta["peak_mem_gb"] == 4.0
    assert meta["j_per_1k_tokens"] == round(100.0 / 0.3, 3)
    metrics = read_json(dest / "metrics.json")
    assert metrics["energy_j"] == 100.0 and metrics["mean_power_w"] == 100.0
    profile = read_json(dest / "profile.json")
    assert profile["peak_mem_gb"] == 4.0 and profile["power_samples"] == 2

    cell = kpi_matrix(root=lab)["cells"]["qwen3-8b"]["tickets"]
    assert cell["j_per_1k_tokens"] == meta["j_per_1k_tokens"]
    assert cell["peak_mem_gb"] == 4.0
    assert cell["load_s"] == 42.0

    other = run_pipeline(model_id="deepseek-r1-qwen-7b", dataset_id="tickets", runner="oracle", root=lab)
    other_meta = read_json(run_dir(other["run_id"], lab) / "meta.json")
    assert other_meta["load_s"] is None and other_meta["prompt_sha"] is None


def test_judge_library_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_dataset(tmp_path, monkeypatch, "qa", "extract")
    fake_power(monkeypatch)
    phases: list[str] = []
    calls: list[dict[str, Any]] = []

    def fake_judge(cases: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        calls.append(kwargs)
        phases.append(read_json(lab / "records" / "pipeline.progress.json")["phase"])
        out = []
        for index, case in enumerate(cases):
            row = {
                **case,
                "judge_score": 1.0,
                "judge_reason": "same",
                "judge_ok": True,
                "judge_format_ok": True,
            }
            out.append(row)
            kwargs["on_row"](index, row)
        return out

    monkeypatch.setattr("dgx_lab.pipeline.judge_cases", fake_judge)
    monkeypatch.setattr("dgx_lab.pipeline._served_ids", lambda base_url, token: {"qwen3-8b", "judge-big"})
    _, predictor = echo_predictor()
    reports: list[tuple[int, int, str]] = []
    result = run_pipeline(
        model_id="qwen3-8b",
        dataset_id="qa",
        library_id="judge",
        root=lab,
        token="t",
        predictor=predictor,
        on_progress=lambda done, total, msg: reports.append((done, total, msg)),
    )
    assert calls[0]["judge_model"] == "qwen3-8b" and calls[0]["task"] == "extract"
    assert phases == ["judging"]
    assert reports[-1] == (3, 3, "judging")
    assert result["metrics"]["judge_score_mean"] == 1.0
    dest = run_dir(result["run_id"], lab)
    meta = read_json(dest / "meta.json")
    assert (
        meta["judge_model"] == "qwen3-8b" and meta["judge_rubric"] == "extract" and meta["judge_rubric_sha"]
    )
    assert load_cases(dest)[0]["judge_reason"] == "same"

    judged = {
        "model_id": "qwen3-8b",
        "dataset_id": "qa",
        "library_id": "judge",
        "runner": "oracle",
        "root": lab,
        "token": "t",
    }
    oracle = run_pipeline(**judged, judge_model="judge-big")
    assert calls[-1]["judge_model"] == "judge-big"
    assert read_json(run_dir(oracle["run_id"], lab) / "meta.json")["judge_model"] == "judge-big"
    with pytest.raises(ValueError, match="needs a served judge model"):
        run_pipeline(**judged)
    with pytest.raises(ValueError, match="nobody is not being served"):
        run_pipeline(**judged, judge_model="nobody")


def test_thinking_off_sends_enable_thinking_false_and_short_budget() -> None:
    import httpx

    from dgx_lab.pipeline import endpoint_generation, predict

    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.read()))
        return httpx.Response(200, json={"choices": [{"message": {"content": "billing"}}], "usage": {}})

    reasoning = {"reasoning": True}
    assert endpoint_generation("endpoint", reasoning, None)["max_tokens"] == 1024
    generation = endpoint_generation("endpoint", reasoning, {"thinking": False})
    assert generation["max_tokens"] == 128
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        predict(
            "endpoint",
            {"messages": [{"role": "user", "content": "x"}]},
            dataset_id="d",
            model="qwen3-8b",
            root=None,
            base_url="http://127.0.0.1:8000",
            token="t",
            generation=generation,
            client=client,
        )
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking" not in sent[0] and sent[0]["max_tokens"] == 128
