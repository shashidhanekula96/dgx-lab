# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model run defaults: validation, resolution order, config_sha parity, the settings route and its audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pipeline_helpers import echo_predictor, fake_power, make_dataset, model_cards

from dgx_lab.api.app import create_app
from dgx_lab.audit import read_audit
from dgx_lab.catalog import list_models, model_by_id
from dgx_lab.model_cards import update_model_settings
from dgx_lab.pipeline import config_sha, run_pipeline
from dgx_lab.settings import resolve_settings, settings_label, validate_defaults
from dgx_lab.sweeps import plan_cells
from dgx_lab.tracking import load_run, write_lock_record


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize")
    make_dataset(tmp_path, monkeypatch, "qa", "extract")
    fake_power(monkeypatch)
    return {"root": root, "models": model_cards(tmp_path, monkeypatch)}


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"generation": {"temperature": 2.5}}, "temperature must be between"),
        ({"generation": {"top_p": 1.5}}, "top_p must be between"),
        ({"generation": {"frequency_penalty": -3}}, "frequency_penalty must be between"),
        ({"generation": {"presence_penalty": 2.1}}, "presence_penalty must be between"),
        ({"generation": {"max_tokens": 0}}, "max_tokens must be a positive integer"),
        ({"generation": {"max_tokens": 1.5}}, "max_tokens must be a positive integer"),
        ({"generation": {"thinking": "yes"}}, "thinking must be true or false"),
        ({"generation": {"concurrency": 0}}, "concurrency must be between 1 and 64"),
        ({"generation": {"concurrency": 65}}, "concurrency must be between 1 and 64"),
        ({"generation": {"concurrency": True}}, "concurrency must be between 1 and 64"),
        ({"generation": {"seed": 1}}, "unknown generation fields: seed"),
        ({"prompt_id": "no-such-template"}, "Unknown prompt template"),
        ({"system_prompt": "x" * 8001}, "at most 8000 characters"),
        ({"system_prompt": "Be brief.", "prompt_id": "categorize-terse"}, "not both"),
        ({"style": "terse"}, "unknown defaults fields: style"),
    ],
)
def test_validation(block: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_defaults(block)


def test_validation_normalizes() -> None:
    clean = validate_defaults(
        {"generation": {"temperature": 1, "max_tokens": "64", "concurrency": 8, "top_p": None}}
    )
    assert clean == {
        "system_prompt": "",
        "prompt_id": None,
        "generation": {"temperature": 1.0, "max_tokens": 64, "concurrency": 8},
    }
    assert validate_defaults(None) == {"system_prompt": "", "prompt_id": None, "generation": {}}


def test_resolution_order() -> None:
    model = {
        "reasoning": False,
        "defaults": {
            "system_prompt": "Base.",
            "prompt_id": None,
            "generation": {"temperature": 0.5, "max_tokens": 64, "concurrency": 4},
        },
    }
    got = resolve_settings(model, generation={"temperature": 0.9, "top_p": None})
    assert got == {
        "generation": {"temperature": 0.9, "max_tokens": 64, "concurrency": 4},
        "system_prompt": "Base.",
        "prompt_id": None,
    }
    assert resolve_settings(model, system_prompt="Mine.")["system_prompt"] == "Mine."
    assert resolve_settings(model, system_prompt="")["system_prompt"] == "Base."
    assert resolve_settings({"reasoning": False}) == {
        "generation": {"temperature": 0, "max_tokens": 128, "concurrency": 1},
        "system_prompt": "",
        "prompt_id": None,
    }
    assert resolve_settings({"reasoning": True})["generation"]["max_tokens"] == 1024
    thinking_off = {"reasoning": True, "defaults": {"generation": {"thinking": False}}}
    assert resolve_settings(thinking_off)["generation"] == {
        "temperature": 0,
        "max_tokens": 128,
        "concurrency": 1,
        "thinking": False,
    }
    assert resolve_settings(thinking_off, generation={"thinking": True})["generation"]["max_tokens"] == 1024
    assert resolve_settings(model, generation={"temperature": 1.0}, runner="decision") == {
        "generation": {},
        "system_prompt": "",
        "prompt_id": None,
    }


def test_default_template_applies_to_its_own_task_only() -> None:
    model = {"defaults": {"system_prompt": "", "prompt_id": "categorize-terse", "generation": {}}}
    assert resolve_settings(model, task="categorize")["prompt_id"] == "categorize-terse"
    assert resolve_settings(model, task="extract")["prompt_id"] is None
    assert resolve_settings(model, task="categorize", system_prompt="Mine.")["prompt_id"] is None
    assert resolve_settings(model, task="categorize", prompt_id="extract-cite")["prompt_id"] == "extract-cite"


def test_settings_label() -> None:
    assert settings_label({"thinking": False, "temperature": 0, "max_tokens": 128, "concurrency": 8}) == (
        "thinking off · temp 0 · 128 tokens · concurrency 8"
    )
    assert settings_label({"temperature": 0.7, "max_tokens": 1024}, reasoning=True, system_prompt="Hi") == (
        "thinking on · temp 0.7 · 1024 tokens · concurrency 1 · system prompt"
    )
    assert settings_label({}) == ""


def test_sweep_cell_config_sha_matches_the_run(lab: dict[str, Path]) -> None:
    update_model_settings(
        "qwen3-8b",
        {
            "system_prompt": "Answer tersely.",
            "generation": {"thinking": False, "temperature": 0, "concurrency": 4},
        },
    )
    cell = plan_cells([("qwen3-8b", "tickets")], root=lab["root"])[0]
    _, predictor = echo_predictor()
    run = run_pipeline(model_id="qwen3-8b", dataset_id="tickets", root=lab["root"], predictor=predictor)
    meta = load_run(run["run_id"], lab["root"])["meta"]
    assert meta["config_sha"] == cell["config_sha"]
    assert meta["generation"] == {
        "temperature": 0.0,
        "max_tokens": 128,
        "concurrency": 4,
        "thinking": False,
        "system_prompt": "Answer tersely.",
    }
    assert meta["settings_label"] == "thinking off · temp 0 · 128 tokens · concurrency 4 · system prompt"
    explicit = plan_cells(
        [("qwen3-8b", "tickets")], generation={"temperature": 0.0, "concurrency": 4}, root=lab["root"]
    )[0]
    assert explicit["config_sha"] == cell["config_sha"]


def test_request_overrides_defaults_on_a_run(lab: dict[str, Path]) -> None:
    update_model_settings("qwen3-8b", {"generation": {"temperature": 0.3, "max_tokens": 64}})
    seen, predictor = echo_predictor()
    run_pipeline(
        model_id="qwen3-8b",
        dataset_id="tickets",
        root=lab["root"],
        predictor=predictor,
        generation={"temperature": 0.8},
    )
    assert seen[0]["generation"] == {"temperature": 0.8, "max_tokens": 64}


def test_concurrency_one_hashes_like_before() -> None:
    before = config_sha(
        generation={"temperature": 0, "max_tokens": 128},
        system_prompt=None,
        judge_model=None,
        decision_adapter="auto",
    )
    now = config_sha(
        generation={"temperature": 0.0, "max_tokens": 128, "concurrency": 1},
        system_prompt="",
        judge_model=None,
        decision_adapter="auto",
    )
    assert before == now


def test_put_settings_route_writes_audits_and_ignores_the_lock(lab: dict[str, Path]) -> None:
    write_lock_record({"model_id": "qwen3-8b", "locked": True}, root=lab["root"])
    client = TestClient(create_app(serve_frontend=False))
    body = {
        "system_prompt": "Be exact.",
        "generation": {"temperature": 0.2, "thinking": False, "concurrency": 8},
    }
    response = client.put("/api/models/qwen3-8b/settings", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["defaults"] == {
        "system_prompt": "Be exact.",
        "prompt_id": None,
        "generation": {"temperature": 0.2, "thinking": False, "concurrency": 8},
    }
    raw = yaml.safe_load((lab["models"] / "qwen3-8b.yaml").read_text(encoding="utf-8"))
    assert raw["defaults"]["generation"]["concurrency"] == 8 and raw["play"]["max_tokens"] == 16
    entry = read_audit(lab["root"])[0]
    assert entry["action"] == "model.settings" and entry["details"]["model_id"] == "qwen3-8b"
    assert entry["details"]["defaults"]["system_prompt"] == "Be exact."
    laya = client.put("/api/models/laya/settings", json=body)
    assert laya.status_code == 400 and "only chat models take run settings" in laya.json()["detail"]
    bad = client.put("/api/models/qwen3-8b/settings", json={"prompt_id": "missing-one"})
    assert bad.status_code == 400
    assert client.put("/api/models/nope/settings", json=body).status_code == 404
    assert (
        client.put("/api/models/qwen3-8b/settings", json={"generation": {"concurrency": 99}}).status_code
        == 422
    )


def test_models_list_always_carries_defaults(lab: dict[str, Path]) -> None:
    assert all(
        model["defaults"] == {"system_prompt": "", "prompt_id": None, "generation": {}}
        for model in list_models()
    )
    update_model_settings("qwen3-8b", {"prompt_id": "categorize-terse"})
    assert model_by_id("qwen3-8b")["defaults"]["prompt_id"] == "categorize-terse"


def test_deleted_template_does_not_wipe_the_rest_of_the_defaults(tmp_path, monkeypatch) -> None:

    from dgx_lab.settings import card_defaults

    raw = {"prompt_id": "gone", "generation": {"concurrency": 8, "thinking": False}}
    assert card_defaults(raw) == {
        "system_prompt": "",
        "prompt_id": "gone",
        "generation": {"concurrency": 8, "thinking": False},
    }
    assert card_defaults({"bogus": 1}) == {"system_prompt": "", "prompt_id": None, "generation": {}}


def test_a_template_that_is_a_model_default_cannot_be_deleted(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from pipeline_helpers import make_dataset, model_cards

    from dgx_lab.api.app import create_app
    from dgx_lab.model_cards import update_model_settings

    make_dataset(tmp_path, monkeypatch, "tickets", "categorize")
    model_cards(tmp_path, monkeypatch)
    api = TestClient(create_app(serve_frontend=False))
    update_model_settings("qwen3-8b", {"prompt_id": "categorize-terse"})
    res = api.delete("/api/prompts/categorize-terse")
    assert res.status_code == 409 and "Qwen3" in res.text  # refused before anything is deleted
