# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""POST /api/playground: served, not served, busy, free text, dataset rows, overrides, nothing written."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import chat_server, make_dataset, model_cards

from dgx_lab import playground
from dgx_lab.api import routes_playground
from dgx_lab.api.app import create_app
from dgx_lab.model_cards import update_model_settings
from dgx_lab.tracking import list_runs


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize")
    model_cards(tmp_path, monkeypatch)
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
    monkeypatch.setattr(playground, "_assert_served", lambda *args, **kwargs: None)
    sent, transport = chat_server(
        content="<think>looks like money</think>billing", completion_tokens=4, prompt_tokens=20
    )
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(
        routes_playground, "try_playground", partial(playground.try_playground, client=client)
    )
    return {"root": root, "sent": sent, "api": TestClient(create_app(serve_frontend=False))}


def test_dataset_row_is_scored(env: dict[str, Any]) -> None:
    response = env["api"].post(
        "/api/playground", json={"model_id": "deepseek-r1-qwen-7b", "dataset_id": "tickets", "index": 0}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["raw"] == "<think>looks like money</think>billing"
    assert body["prediction"] == "billing" and body["reference"] == "billing"
    assert body["scored"]["ok"] is True and body["scored"]["f1"] == 1.0
    assert body["messages"] == env["sent"][0]["messages"]
    assert body["params"] == {"model": "deepseek-r1-qwen-7b", "max_tokens": 1024, "temperature": 0}
    assert body["completion_tokens"] == 4 and body["prompt_tokens"] == 20 and body["tokens_per_second"] > 0
    assert body["effective"]["generation"] == {"temperature": 0, "max_tokens": 1024, "concurrency": 1}
    assert list_runs(env["root"]) == []


def test_free_text_without_a_dataset(env: dict[str, Any]) -> None:
    body = env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "user": "Say hi."}).json()
    assert body["messages"] == [{"role": "user", "content": "Say hi."}]
    assert body["reference"] is None and body["scored"] is None
    assert env["api"].post("/api/playground", json={"model_id": "qwen3-8b"}).status_code == 400


def test_overrides_and_model_defaults(env: dict[str, Any]) -> None:
    update_model_settings(
        "qwen3-8b", {"system_prompt": "Base prompt.", "generation": {"max_tokens": 32, "concurrency": 8}}
    )
    body = (
        env["api"]
        .post(
            "/api/playground",
            json={"model_id": "qwen3-8b", "user": "x", "generation": {"temperature": 0.7, "thinking": False}},
        )
        .json()
    )
    assert body["messages"][0] == {"role": "system", "content": "Base prompt."}
    assert body["params"]["temperature"] == 0.7 and body["params"]["max_tokens"] == 32
    assert body["params"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "concurrency" not in env["sent"][-1]
    assert body["effective"]["system_prompt"] == "Base prompt."
    own = (
        env["api"]
        .post("/api/playground", json={"model_id": "qwen3-8b", "user": "x", "system_prompt": "Mine."})
        .json()
    )
    assert own["messages"][0]["content"] == "Mine."
    templated = (
        env["api"]
        .post(
            "/api/playground",
            json={"model_id": "qwen3-8b", "dataset_id": "tickets", "prompt_id": "categorize-terse"},
        )
        .json()
    )
    assert templated["messages"][0]["content"].startswith("You are a precise classifier.")
    assert templated["effective"]["prompt_id"] == "categorize-terse"


def test_not_served_uses_the_run_page_wording(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise ValueError("qwen3-8b is not being served")

    monkeypatch.setattr(playground, "_assert_served", refuse)
    response = env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "user": "x"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Qwen3 8B is not serving. Serve it on Models."
    assert env["sent"] == []


def test_busy_while_scoring_or_swapping(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(playground, "pipeline_progress", lambda root=None: {"active": True})
    assert env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "user": "x"}).status_code == 409
    monkeypatch.setattr(playground, "pipeline_progress", lambda root=None: {"active": False})
    monkeypatch.setattr("dgx_lab.model_server.serving_busy", lambda: "the model server is switching to laya")
    response = env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "user": "x"})
    assert response.status_code == 409 and "switching" in response.json()["detail"]
    assert env["sent"] == []


def test_bad_requests(env: dict[str, Any]) -> None:
    api = env["api"]
    assert api.post("/api/playground", json={"model_id": "laya", "user": "x"}).status_code == 400
    assert api.post("/api/playground", json={"model_id": "nope", "user": "x"}).status_code == 404
    assert (
        api.post(
            "/api/playground", json={"model_id": "qwen3-8b", "dataset_id": "tickets", "index": 99}
        ).status_code
        == 400
    )
    both = {"model_id": "qwen3-8b", "user": "x", "system_prompt": "a", "prompt_id": "categorize-terse"}
    assert api.post("/api/playground", json=both).status_code == 400
    wrong_task = {"model_id": "qwen3-8b", "dataset_id": "tickets", "prompt_id": "extract-cite"}
    assert api.post("/api/playground", json=wrong_task).status_code == 400


def test_free_text_gets_the_default_template_like_a_real_run(env: dict[str, Any]) -> None:
    update_model_settings("qwen3-8b", {"prompt_id": "categorize-terse"})
    free = env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "user": "hello there"}).json()
    row = env["api"].post("/api/playground", json={"model_id": "qwen3-8b", "dataset_id": "tickets"}).json()
    assert free["effective"]["prompt_id"] == row["effective"]["prompt_id"] == "categorize-terse"
    assert free["messages"][0]["content"].startswith("You are a precise classifier.")
    assert "hello there" in free["messages"][-1]["content"]
