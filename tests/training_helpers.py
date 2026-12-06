"""A small training lab shared by the preflight and API tests: dataset, model cards, installed Laya, nothing using the GPU."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pipeline_helpers import make_dataset, model_cards

from dgx_lab.training import store
from dgx_lab.training.config import validate_config

RAW = {"name": "tuned-a", "base_model": "laya", "dataset_id": "tickets"}


def make_lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int = 1200, task: str = "categorize"
) -> Path:
    lab = make_dataset(tmp_path, monkeypatch, "tickets", task, rows=rows)
    cards = model_cards(tmp_path, monkeypatch)
    weights = lab / "models" / "laya"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    monkeypatch.setenv("DGX_LAB_TRAINER_STUB", "1")
    monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": None})
    monkeypatch.setattr("dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": False})
    monkeypatch.setattr(
        "dgx_lab.training.preflight.package_status", lambda: {"peft": "1", "accelerate": "1", "laya": "1"}
    )
    monkeypatch.setattr("dgx_lab.training.preflight.gpu_snapshot", lambda: {"ok": False})
    # Size checks are written for the reference box (DGX Spark, 119 GB unified memory), not the test runner.
    monkeypatch.setattr("dgx_lab.training.preflight._system_memory_gb", lambda: 119.0)
    monkeypatch.setattr(
        "dgx_lab.training.runner.provenance", lambda *a, **k: {"config_sha": "x", "dataset_sha256": {}}
    )
    (cards / "tuned-real.yaml").write_text(
        "id: tuned-real\nname: Tuned real\nrole: serve\nengine: laya\nlocal_dir: tuned-real\nparams_b: 0.42\n",
        encoding="utf-8",
    )
    return lab


def rewrite_split(lab: Path, split: str, rows: list[dict[str, Any]]) -> None:
    path = lab / "datasets" / "tickets" / f"{split}.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def read_split(lab: Path, split: str) -> list[dict[str, Any]]:
    path = lab / "datasets" / "tickets" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def finished_run(
    lab: Path, *, name: str = "past", base: str = "laya", seconds: float = 250.0, total_steps: int = 100
) -> str:
    """A succeeded run on disk with a measured duration."""
    cfg = validate_config(
        {"name": name, "base_model": base, "dataset_id": "tickets"}, {"engine": "laya", "params_b": 0.42}
    )
    run_id = store.create(cfg, {}, lab)
    store.update_status(run_id, lab, state="succeeded", total_steps=total_steps, step=total_steps)
    (store.run_path(run_id, lab) / "result.json").write_text(
        json.dumps({"seconds": seconds}), encoding="utf-8"
    )
    rate = seconds / total_steps
    for step in (
        1,
        total_steps // 2,
        total_steps,
    ):  # step lines carry the seconds-per-step the estimate reads
        store.append_metric(
            run_id,
            {"kind": "step", "step": step, "t": step * rate, "loss": 1.0, "lr": 1e-4, "epoch": 1.0},
            lab,
        )
    return run_id
