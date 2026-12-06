# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Catalog and phase board tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from dgx_lab.catalog import (
    CatalogLockedError,
    catalog_serve,
    delete_dataset,
    delete_model,
    list_datasets,
    list_models,
    phase_board,
)
from dgx_lab.experiments import delete_experiment, experiments_dir, list_experiments
from dgx_lab.tracking import write_lock_record


def test_models_see_local_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = tmp_path / "lab"
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"0123456789")
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    models = {m["id"]: m for m in list_models(lab_root=lab)}
    assert models["qwen3-8b"]["status"] == "installed"
    assert models["qwen3-8b"]["alignment"] == "hybrid"
    assert models["qwen3-8b"]["reasoning"] is True
    assert models["qwen3-8b"]["play"]["max_tokens"] == 16
    assert models["qwen3-8b"]["play"]["thinking"] is False
    assert models["qwen3-8b"]["play"]["observation_format"] == "structured"
    assert models["laya"]["play"]["observation_format"] == "structured"
    assert models["laya-snake"]["play"]["observation_format"] == "screen"
    assert set(models) == {
        "deepseek-r1-qwen-7b",
        "jev-9b",
        "laya",
        "laya-bitext",
        "laya-snake",
        "qwen2.5-vl-3b",
        "qwen3-8b",
        "ollama-qwen3-8b",
        "ollama-qwen3-tiny",
        "openrouter-example",
    }
    assert models["laya"]["alignment"] == "rlcd"
    assert models["laya"]["engine"] == "laya"
    assert models["laya"]["status"] == "missing"
    assert models["jev-9b"]["alignment"] == "rlcd"
    assert models["jev-9b"]["engine"] == "jev"
    assert models["jev-9b"]["attachable"] is True
    assert models["deepseek-r1-qwen-7b"]["alignment"] == "rlvr"
    assert models["deepseek-r1-qwen-7b"]["reasoning"] is True


def test_catalog_serve_is_vllm_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = tmp_path / "lab"
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    with pytest.raises(ValueError, match="decision runner"):
        catalog_serve("laya", lab_root=lab)
    with pytest.raises(ValueError, match="not installed"):
        catalog_serve("jev-9b", lab_root=lab)
    with pytest.raises(ValueError, match="not installed"):
        catalog_serve("qwen3-8b", lab_root=lab)
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    env = catalog_serve("qwen3-8b", lab_root=lab)
    assert env["served_name"] == "qwen3-8b"
    assert env["engine"] == "vllm"
    jev = lab / "models" / "jev-9b"
    jev.mkdir(parents=True)
    (jev / "model.safetensors").write_bytes(b"x")
    jev_env = catalog_serve("jev-9b", lab_root=lab)
    assert jev_env["engine"] == "jev"
    assert jev_env["served_name"] == "jev-decision"
    assert "jev-vllm.compose.yaml" in jev_env["compose"]


def test_datasets_materialize(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    rows = list_datasets(lab_root=lab)
    by_id = {d["id"]: d for d in rows}
    assert by_id["rlcd-choice-large"]["ready"] is True
    assert by_id["rlcd-choice-large"]["splits"]["gold"] == 100
    assert by_id["rlcd-noul-large"]["splits"]["gold"] == 100
    assert by_id["rlcd-sentiment-large"]["splits"]["gold"] == 100
    assert by_id["rlcd-sentiment-large"]["task"] == "categorize"
    assert (lab / "datasets" / "rlcd-choice-large" / "gold.jsonl").exists()


def test_phase_board_ready_through_adapt(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    for name in ("support-category", "support-intent", "support-sentiment"):
        dest = lab / "datasets" / name
        dest.mkdir(parents=True)
        (dest / "gold.jsonl").write_text('{"id":"g"}\n', encoding="utf-8")
        (dest / "train.jsonl").write_text('{"id":"t"}\n', encoding="utf-8")
        (dest / "test.jsonl").write_text('{"id":"e"}\n', encoding="utf-8")
    board = {p["id"]: p for p in phase_board(lab_root=lab)}
    assert set(board) == {1, 2}
    assert board[1]["state"] == "ready"
    assert board[2]["state"] == "ready"


def test_delete_model_weights_and_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = tmp_path / "lab"
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    write_lock_record({"model_dir": str(weights)}, root=lab)
    with pytest.raises(CatalogLockedError):
        delete_model("qwen3-8b", lab_root=lab, remove_weights=True)
    lock_path = lab / "records" / "runtime.lock.json"
    lock_path.unlink()
    planned = delete_model("qwen3-8b", lab_root=lab, remove_weights=True, preview=True)
    assert planned["preview"] is True
    assert any("qwen3-8b" in path for path in planned["paths"])
    gone = delete_model("qwen3-8b", lab_root=lab, remove_weights=True)
    assert gone["deleted"] is True
    assert not weights.exists()
    models = {item["id"]: item for item in list_models(lab_root=lab)}
    assert models["qwen3-8b"]["status"] == "missing"


def test_delete_dataset_local_copy(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    list_datasets(lab_root=lab)
    dest = lab / "datasets" / "snake"
    assert dest.exists()
    gone = delete_dataset("snake", lab_root=lab, remove_local=True)
    assert gone["deleted"] is True
    assert not dest.exists()


def test_delete_experiment_yaml(tmp_path: Path) -> None:
    directory = experiments_dir(tmp_path)
    directory.mkdir(parents=True)
    (directory / "base.yaml").write_text("name: base\n", encoding="utf-8")
    (directory / "scratch.yaml").write_text("name: scratch\nmodel: {served_name: x}\n", encoding="utf-8")
    ids = {item["id"] for item in list_experiments(tmp_path)}
    assert "scratch" in ids
    with pytest.raises(ValueError, match="base.yaml"):
        delete_experiment("base", root=tmp_path)
    gone = delete_experiment("scratch", root=tmp_path)
    assert gone["deleted"] is True
    assert not (directory / "scratch.yaml").exists()
