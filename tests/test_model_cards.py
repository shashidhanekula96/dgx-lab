# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model cards from the UI: validation, create/update, lock refusal, audit, routes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from dgx_lab import catalog
from dgx_lab.api.app import create_app
from dgx_lab.audit import audit, read_audit
from dgx_lab.catalog import CatalogLockedError, delete_dataset, delete_model, list_models
from dgx_lab.model_cards import create_model_card, update_model_card, validate_card
from dgx_lab.tracking import write_lock_record

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    lab = tmp_path / "lab"
    configs = tmp_path / "repo"
    shutil.copytree(REPO / "configs" / "models", configs / "configs" / "models")
    monkeypatch.setattr(catalog, "repo_root", lambda: configs)
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    return lab, configs / "configs" / "models"


def _card(**overrides: Any) -> dict[str, Any]:
    card: dict[str, Any] = {
        "id": "mistral-7b",
        "name": "Mistral 7B Instruct",
        "repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "dtype": "bfloat16",
        "params_b": 7.2,
        "reasoning": False,
        "tasks": ["categorize", "route"],
        "license": "apache-2.0",
        "serve": {
            "max_model_len": 16384,
            "gpu_memory_utilization": 0.6,
            "extra_args": ["--enable-prefix-caching"],
        },
    }
    card.update(overrides)
    return card


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "Bad Id"}, "id must look like"),
        ({"id": "../etc"}, "id must look like"),
        ({"repo": "no-slash"}, "repo must look like org/name"),
        ({"repo": "org/name; rm -rf"}, "repo must look like"),
        ({"engine": "laya"}, "engine must be one of: ollama, openai, vllm"),
        ({"role": "adapt"}, "role must be serve"),
        ({"local_dir": "../escape"}, "local_dir must look like"),
        ({"served_name": "bad name"}, "served_name must look like"),
        ({"dtype": "int3"}, "dtype must be one of"),
        ({"params_b": -1}, "params_b"),
        ({"params_b": True}, "params_b"),
        ({"reasoning": "yes"}, "reasoning must be"),
        ({"tasks": ["dance"]}, "unknown tasks: dance"),
        ({"revision": "main"}, "40-character commit sha"),
        ({"serve": {"max_model_len": 10}}, "max_model_len"),
        ({"serve": {"gpu_memory_utilization": 0.99}}, "gpu_memory_utilization"),
        ({"serve": {"extra_args": ["--api-key=x"]}}, "may not set --api-key"),
        ({"serve": {"extra_args": ["$(whoami)"]}}, "unsafe"),
        ({"serve": {"tensor_parallel": 2}}, "unknown serve keys"),
        ({"play": {}}, "unknown model card fields: play"),
        ({"name": ""}, "name is required"),
    ],
)
def test_validation(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_card(_card(**overrides))


def test_validation_defaults() -> None:
    clean = validate_card({"id": "tiny", "name": "Tiny", "repo": "org/tiny"})
    assert clean["engine"] == "vllm" and clean["role"] == "serve"
    assert clean["local_dir"] == "tiny" and clean["served_name"] == "tiny"
    assert "serve" not in clean


def test_create_writes_yaml_and_refuses_overwrite(env: tuple[Path, Path]) -> None:
    lab, models_dir = env
    card = create_model_card(_card())
    assert card["id"] == "mistral-7b" and card["status"] == "missing"
    assert card["serve"]["max_model_len"] == 16384
    raw = yaml.safe_load((models_dir / "mistral-7b.yaml").read_text(encoding="utf-8"))
    assert raw["repo"] == "mistralai/Mistral-7B-Instruct-v0.3" and raw["engine"] == "vllm"
    with pytest.raises(FileExistsError):
        create_model_card(_card(name="Again"))
    with pytest.raises(FileExistsError):
        create_model_card(_card(id="qwen3-8b", local_dir="other", served_name="other"))
    with pytest.raises(ValueError, match="local_dir qwen3-8b is already used"):
        create_model_card(_card(id="fresh", local_dir="qwen3-8b"))
    with pytest.raises(ValueError, match="served_name qwen3-8b is already used"):
        create_model_card(_card(id="fresh", served_name="qwen3-8b"))
    entry = read_audit(lab)[0]
    assert entry["action"] == "model.create" and entry["details"]["model_id"] == "mistral-7b"
    assert entry["user"]


def test_update_keeps_other_fields_and_refuses_lock(env: tuple[Path, Path]) -> None:
    lab, models_dir = env
    updated = update_model_card(
        "qwen3-8b",
        {
            "name": "Qwen3 8B (long ctx)",
            "repo": "Qwen/Qwen3-8B",
            "tasks": ["smoke", "categorize"],
            "reasoning": True,
            "alignment": "hybrid",
            "serve": {"max_model_len": 32768},
        },
    )
    assert updated["name"] == "Qwen3 8B (long ctx)"
    raw = yaml.safe_load((models_dir / "qwen3-8b.yaml").read_text(encoding="utf-8"))
    assert raw["serve"]["max_model_len"] == 32768 and raw["play"]["max_tokens"] == 16
    assert raw["phase"] == 1 and raw["campaign"]["disable_thinking"] is True
    entry = read_audit(lab)[0]
    assert entry["action"] == "model.update" and "name" in entry["details"]["changed"]
    with pytest.raises(ValueError, match="cannot be changed"):
        update_model_card("qwen3-8b", _card(id="other"))
    with pytest.raises(KeyError):
        update_model_card("nope", _card(id="nope"))
    # jev keeps its own engine on edit
    jev = update_model_card(
        "jev-9b", {"name": "JEV", "repo": "autotrust/JEV-9B", "engine": "jev", "served_name": "jev-decision"}
    )
    assert jev["engine"] == "jev"
    write_lock_record({"model_id": "qwen3-8b", "locked": True}, root=lab)
    with pytest.raises(CatalogLockedError):
        update_model_card("qwen3-8b", {"name": "x", "repo": "Qwen/Qwen3-8B"})


def test_delete_audited(env: tuple[Path, Path], tmp_path: Path) -> None:
    lab, _ = env
    (lab / "models" / "deepseek-r1-qwen-7b").mkdir(parents=True)
    (lab / "models" / "deepseek-r1-qwen-7b" / "model.safetensors").write_bytes(b"x")
    delete_model("deepseek-r1-qwen-7b", lab_root=lab, preview=True)
    assert read_audit(lab) == []
    delete_model("deepseek-r1-qwen-7b", lab_root=lab)
    entry = read_audit(lab)[0]
    assert entry["action"] == "model.delete" and entry["details"]["model_id"] == "deepseek-r1-qwen-7b"
    configs = tmp_path / "repo"
    (configs / "configs" / "datasets").mkdir(parents=True)
    (configs / "configs" / "datasets" / "toy.yaml").write_text("id: toy\nname: Toy\ntask: categorize\n")
    (lab / "datasets" / "toy").mkdir(parents=True)
    delete_dataset("toy", lab_root=lab, config_root=configs)
    assert read_audit(lab)[0]["action"] == "dataset.delete"


def test_audit_lines(env: tuple[Path, Path]) -> None:
    lab, _ = env
    audit("serve", model_id="a", job_id="j1")
    audit("serve.stop", model_id="a")
    lines = [json.loads(line) for line in (lab / "audit.jsonl").read_text().splitlines()]
    assert [line["action"] for line in lines] == ["serve", "serve.stop"]
    assert set(lines[0]) == {"ts", "action", "user", "details"}
    assert lines[0]["details"] == {"model_id": "a", "job_id": "j1"}


def test_routes(env: tuple[Path, Path]) -> None:
    lab, _ = env
    client = TestClient(create_app(serve_frontend=False))
    created = client.post("/api/models", json=_card())
    assert created.status_code == 200, created.text
    assert created.json()["served_name"] == "mistral-7b"
    assert client.post("/api/models", json=_card()).status_code == 409
    assert client.post("/api/models", json=_card(id="x y")).status_code == 400
    # repo is optional on the wire (Ollama / endpoint cards); a vllm card without one fails validation.
    assert client.post("/api/models", json={"name": "no repo"}).status_code == 400
    edited = client.put("/api/models/mistral-7b", json=_card(name="Mistral 7B v0.3", serve=None))
    assert edited.status_code == 200 and edited.json()["name"] == "Mistral 7B v0.3"
    assert edited.json()["serve"] == {}
    assert client.put("/api/models/missing", json=_card(id="missing")).status_code == 404
    write_lock_record({"model_id": "mistral-7b", "locked": True}, root=lab)
    assert client.put("/api/models/mistral-7b", json=_card()).status_code == 409
    ids = {m["id"] for m in client.get("/api/models").json()["models"]}
    assert "mistral-7b" in ids
    assert {m["id"] for m in list_models(lab_root=lab)} == ids
    actions = [entry["action"] for entry in read_audit(lab)]
    assert actions.count("model.create") == 1 and actions.count("model.update") == 1
