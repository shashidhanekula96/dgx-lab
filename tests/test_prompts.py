# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Prompt templates: render, sha, task checks and routes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import echo_predictor, fake_power, make_dataset

from dgx_lab.api.app import create_app
from dgx_lab.pipeline import run_pipeline
from dgx_lab.prompts import get_prompt, list_prompts, prompt_sha, render, save_prompt, validate_prompt
from dgx_lab.tracking import load_cases, read_json, run_dir

CARD = {"id": "terse", "task": "categorize", "system": "Labels: {labels}", "user": "Text: {text}\n{unknown}"}


@pytest.fixture()
def prompt_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "prompts"
    monkeypatch.setattr("dgx_lab.prompts.prompts_dir", lambda config_root=None: folder)
    return folder


def test_render_new_record_uses_fields() -> None:
    row = {"messages": [{"role": "user", "content": "orig"}], "fields": {"text": "hello", "labels": "a, b"}}
    assert render(CARD, row) == [
        {"role": "system", "content": "Labels: a, b"},
        {"role": "user", "content": "Text: hello\n{unknown}"},
    ]


def test_render_old_record_exposes_input() -> None:
    row = {"messages": [{"role": "user", "content": "Reply with one label.\n\nhello"}]}
    card = {"id": "wrap", "task": "categorize", "system": "", "user": "{input}\n\nLabel only. {text}"}
    assert render(card, row) == [
        {"role": "user", "content": "Reply with one label.\n\nhello\n\nLabel only. {text}"}
    ]


def test_shipped_templates_work_on_old_and_new_records() -> None:
    old = {"messages": [{"role": "user", "content": "Context: c\n\nQuestion: q"}]}
    new = {**old, "fields": {"context": "c", "question": "q"}}
    shipped = {card["id"]: card for card in list_prompts()}
    assert {"categorize-terse", "extract-cite"} <= set(shipped)
    for card in shipped.values():
        for row in (old, new):
            user = render(card, row)[-1]["content"]
            assert "Question: q" in user and "{" not in user


def test_prompt_sha_and_validation() -> None:
    expected = hashlib.sha256(b"Labels: {labels}\n\0\nText: {text}\n{unknown}").hexdigest()
    assert prompt_sha(CARD) == expected
    assert prompt_sha({**CARD, "system": "x"}) != expected
    with pytest.raises(ValueError, match="task is required"):
        validate_prompt({"id": "x", "user": "u"})
    with pytest.raises(ValueError, match="Invalid dataset id"):
        validate_prompt({"id": "Bad Id", "task": "categorize", "user": "u"})


def test_task_mismatch_and_runner_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_dir: Path
) -> None:
    lab = make_dataset(tmp_path, monkeypatch, "qa", "extract")
    save_prompt(CARD)
    _, predictor = echo_predictor()
    with pytest.raises(ValueError, match="is for task categorize"):
        run_pipeline(model_id="qwen3-8b", dataset_id="qa", root=lab, predictor=predictor, prompt_id="terse")
    with pytest.raises(ValueError, match="endpoint runner"):
        run_pipeline(model_id="qwen3-8b", dataset_id="qa", runner="oracle", root=lab, prompt_id="terse")
    with pytest.raises(ValueError, match="not both"):
        run_pipeline(
            model_id="qwen3-8b",
            dataset_id="qa",
            root=lab,
            predictor=predictor,
            prompt_id="terse",
            system_prompt="s",
        )


def test_run_renders_rows_and_records_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_dir: Path
) -> None:
    lab = make_dataset(tmp_path, monkeypatch, fields=True)
    fake_power(monkeypatch)
    card = save_prompt(CARD)
    seen, predictor = echo_predictor()
    result = run_pipeline(
        model_id="qwen3-8b", dataset_id="tickets", root=lab, predictor=predictor, prompt_id="terse"
    )
    assert seen[0]["messages"][0] == {"role": "system", "content": "Labels: billing, tech"}
    assert seen[0]["messages"][1]["content"].startswith("Text: ticket gold 0")
    dest = run_dir(result["run_id"], lab)
    assert load_cases(dest)[0]["prompt"].startswith("Text: ticket gold 0")
    meta = read_json(dest / "meta.json")
    assert meta["prompt_id"] == "terse" and meta["prompt_sha"] == card["prompt_sha"]
    assert (lab / "pipeline" / "tickets-qwen3-8b-endpoint-gold-terse.yaml").exists()
    plain = run_pipeline(model_id="qwen3-8b", dataset_id="tickets", root=lab, predictor=predictor)
    plain_meta = read_json(run_dir(plain["run_id"], lab) / "meta.json")
    assert plain_meta["prompt_id"] is None and plain_meta["prompt_sha"] is None


def test_prompt_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt_dir: Path) -> None:
    make_dataset(tmp_path, monkeypatch, fields=False)
    client = TestClient(create_app(serve_frontend=False))
    created = client.post("/api/prompts", json=CARD)
    assert created.status_code == 200 and created.json()["prompt_sha"] == prompt_sha(CARD)
    assert client.post("/api/prompts", json=CARD).status_code == 400
    assert client.post("/api/prompts", json={"id": "x", "user": "u"}).status_code == 400
    assert [p["id"] for p in client.get("/api/prompts", params={"task": "categorize"}).json()["prompts"]] == [
        "terse"
    ]
    assert client.get("/api/prompts", params={"task": "extract"}).json()["prompts"] == []
    updated = client.put("/api/prompts/terse", json={**CARD, "user": "{input} !"})
    assert updated.status_code == 200 and get_prompt("terse")["user"] == "{input} !"
    assert client.put("/api/prompts/missing", json=CARD).status_code == 404
    preview = client.post("/api/prompts/terse/preview", json={"dataset_id": "tickets", "split": "gold"})
    assert preview.status_code == 200
    rows = preview.json()["rows"]
    assert len(rows) == 3
    assert rows[0]["messages"][-1]["content"].endswith("ticket gold 0 about billing !")
    assert client.get("/api/prompts/terse").status_code == 200
    assert client.delete("/api/prompts/terse").json()["deleted"] is True
    assert client.get("/api/prompts/terse").status_code == 404
