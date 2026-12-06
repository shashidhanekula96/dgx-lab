# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Training core: config rules, run store, the stub trainer through the real worker subprocess, and the GPU guard."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pipeline_helpers import make_dataset, model_cards

from dgx_lab.jobs import JobBusy, active_job, get_job
from dgx_lab.training import runner, store
from dgx_lab.training.config import (
    DEFAULTS,
    apply_preset,
    derived,
    effective_batch,
    settings_label,
    validate_config,
)

LAYA = {"engine": "laya", "params_b": 0.42}
CHAT = {"engine": "vllm", "params_b": 8.2}


def _raw(**extra: Any) -> dict[str, Any]:
    return {"name": "tuned-a", "base_model": "laya", "dataset_id": "tickets", **extra}


def test_laya_defaults_match_the_fit_script() -> None:
    cfg = validate_config(_raw(), LAYA)
    assert cfg["trainer"] == "laya" and cfg["method"] == "full"
    hyper = cfg["hyper"]
    assert (hyper["epochs"], hyper["micro_batch"], hyper["grad_accum"]) == (2, 8, 8)
    assert (hyper["lr_encoder"], hyper["lr_head"], hyper["weight_decay"]) == (2.5e-5, 1e-4, 0.01)
    assert cfg["laya"] == {"noise_start": 0.4, "noise_end": 0.1, "group_size": 4, "calib_rows": 400}
    assert effective_batch(cfg) == 64
    assert derived(cfg, 11472) == {"effective_batch": 64, "steps_per_epoch": 180, "total_steps": 360}


def test_chat_models_are_lora_and_big_ones_cannot_full_tune() -> None:
    cfg = validate_config(_raw(base_model="qwen3-8b"), CHAT)
    assert (
        cfg["trainer"] == "lora"
        and cfg["method"] == "lora"
        and cfg["lora"]["rank"] == 16
        and "laya" not in cfg
    )
    with pytest.raises(ValueError, match="use LoRA"):
        validate_config(_raw(base_model="qwen3-8b", method="full"), CHAT)
    small = validate_config(_raw(base_model="tiny", method="full"), {"engine": "vllm", "params_b": 0.5})
    assert small["method"] == "full" and "lora" not in small and small["hyper"]["lr"] == 2e-5
    with pytest.raises(ValueError, match="full fine-tune"):
        validate_config(_raw(method="lora"), LAYA)


@pytest.mark.parametrize(
    "raw, message",
    [
        (_raw(name="Bad Name"), "name must be"),
        (_raw(name="laya"), "differ from the base"),
        (_raw(hyper={"epochs": 0}), "epochs must be between"),
        (_raw(hyper={"epochs": 1.5}), "whole number"),
        (_raw(hyper={"lr_head": "fast"}), "must be a number"),
        (_raw(hyper={"scheduler": "step"}), "scheduler must be one of"),
        (_raw(hyper={"nope": 1}), "unknown hyper setting"),
        (_raw(data={"val_fraction": 0.9}), "val_fraction must be between"),
        (_raw(data={"seed": -1}), "seed must be"),
        (_raw(laya={"noise_start": 0.1, "noise_end": 0.4}), "noise_end must not exceed"),
        (_raw(trainer="stub"), "stub trainer is for tests"),
    ],
)
def test_validation_messages(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_config(raw, LAYA)


def test_presets_overlay_without_changing_other_defaults() -> None:
    quick = apply_preset(_raw(), "quick", "laya")
    assert quick["hyper"]["epochs"] == 1 and quick["data"]["limit"] == 500
    thorough = apply_preset(_raw(), "thorough", "laya")
    assert thorough["hyper"]["epochs"] == DEFAULTS["laya"]["hyper"]["epochs"] * 2
    assert thorough["hyper"]["lr_head"] == pytest.approx(DEFAULTS["laya"]["hyper"]["lr_head"] * 0.5)
    validate_config(thorough, LAYA)
    assert "LoRA r16" in settings_label(validate_config(_raw(), CHAT))


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize", rows=40)
    model_cards(tmp_path, monkeypatch)
    monkeypatch.setenv("DGX_LAB_TRAINER_STUB", "1")
    monkeypatch.setattr(
        "dgx_lab.training.runner.model_server_status", lambda: {"model_id": None}, raising=False
    )
    monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": None})
    monkeypatch.setattr(
        "dgx_lab.training.runner.provenance", lambda *a, **k: {"config_sha": "x", "dataset_sha256": {}}
    )
    yield root
    end = (
        time.time() + 15
    )  # the job thread outlives its worker by a moment; the next test needs the GPU key free
    while active_job(store.TRAIN_RESOURCE) and time.time() < end:
        time.sleep(0.1)


def _wait(run_id: str, root: Path, timeout: float = 30.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        status = store.read_status(run_id, root)
        if status["state"] not in store.ACTIVE_STATES:
            return status
        time.sleep(0.1)
    raise AssertionError("training run did not finish")


def _wait_job(job_id: str, root: Path, expected: str) -> None:
    end = time.time() + 15
    while get_job(job_id, root)["status"] in {"queued", "running"} and time.time() < end:
        time.sleep(0.1)
    assert get_job(job_id, root)["status"] == expected


def _stub(**extra: Any) -> dict[str, Any]:
    stub = {"delay_s": 0.0, **extra.pop("stub", {})}
    return {
        "name": "tuned-stub",
        "base_model": "laya",
        "trainer": "stub",
        "dataset_id": "tickets",
        "data": {"limit": 64},
        "hyper": {"epochs": 2, "micro_batch": 4, "grad_accum": 2},
        "stub": stub,
        **extra,
    }


def test_stub_run_through_the_real_worker(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "check_startable", lambda *a, **k: None)
    started = runner.start(_stub(), root=lab)
    run_id = started["run"]["id"]
    status = _wait(run_id, lab)
    assert status["state"] == "succeeded" and status["phase"] == "done", status
    assert status["step"] == status["total_steps"] == 16
    metrics = store.read_metrics(run_id, lab)
    assert len(metrics["steps"]) == 16 and len(metrics["evals"]) == 2
    assert metrics["steps"][0]["loss"] > metrics["steps"][-1]["loss"]
    assert {"step", "epoch", "loss", "lr", "grad_norm", "tokens_per_s", "gpu_w", "mem_gb"} <= set(
        metrics["steps"][0]
    )
    result = store.read_result(run_id, lab)
    assert (
        result and result["seconds"] >= 0 and len(result["checkpoints"]) == 2 and result["model_id"] is None
    )
    assert store.summary(run_id, lab)["best"]["step"] in {8, 16}
    assert store.training_busy(lab) is None
    _wait_job(started["job"]["id"], lab, "succeeded")


def test_stop_then_resume(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "check_startable", lambda *a, **k: None)
    started = runner.start(
        _stub(stub={"delay_s": 0.15}, hyper={"epochs": 4, "micro_batch": 4, "grad_accum": 2}), root=lab
    )
    run_id = started["run"]["id"]
    while store.read_status(run_id, lab)["step"] < 3:
        time.sleep(0.05)
    assert store.training_busy(lab) and "tuned-stub" in store.training_busy(lab)
    runner.cancel(run_id, lab)
    stopped = _wait(run_id, lab)
    assert stopped["state"] == "cancelled" and 3 <= stopped["step"] < stopped["total_steps"]
    done_at = stopped["step"]
    runner.resume(run_id, root=lab)
    resumed = _wait(run_id, lab, timeout=60)
    assert resumed["state"] == "succeeded" and resumed["step"] == resumed["total_steps"]
    steps = [line["step"] for line in store.read_metrics(run_id, lab)["steps"]]
    assert steps[:done_at] == list(range(1, done_at + 1)) and steps[-1] == resumed["total_steps"]


def test_guards_and_delete(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "check_startable", lambda *a, **k: None)
    started = runner.start(
        _stub(stub={"delay_s": 0.2}, hyper={"epochs": 3, "micro_batch": 4, "grad_accum": 2}), root=lab
    )
    run_id = started["run"]["id"]
    with pytest.raises(JobBusy):
        runner.start(_stub(name="second"), root=lab)
    from dgx_lab.model_server import serving_busy, start_model_server

    assert "using the GPU" in str(serving_busy())
    monkeypatch.setattr("dgx_lab.model_server._serve_spec", lambda model_id: None)
    with pytest.raises(ValueError, match="using the GPU"):
        start_model_server("qwen3-8b")
    with pytest.raises(ValueError, match="stop the training run"):
        store.delete(run_id, lab)
    runner.cancel(run_id, lab)
    _wait(run_id, lab)
    assert store.delete(run_id, lab) and run_id not in [item["id"] for item in store.list_runs(lab)]


def test_dead_worker_reads_as_interrupted(lab: Path) -> None:
    run_id = store.create(validate_config(_raw(), LAYA), {}, lab)
    store.update_status(run_id, lab, state="running", pid=2_000_000_000)
    assert store.read_status(run_id, lab)["state"] == "interrupted"
    assert store.training_busy(lab) is None


def test_unknown_run_ids_are_refused(lab: Path) -> None:
    with pytest.raises(ValueError):
        store.run_path("../etc", lab)
    with pytest.raises(FileNotFoundError):
        store.read_status("20260101T000000Z-deadbeef", lab)


def test_validation_split_keeps_repeated_prompts_together() -> None:
    from dgx_lab.training.data import row_prompt, split_rows

    rows = [
        {"id": i, "messages": [{"role": "user", "content": f"ticket {i % 30}"}], "reference": "a"}
        for i in range(300)
    ]
    train, val = split_rows(rows, 0.1, seed=3)
    assert len(train) + len(val) == 300 and len(val) >= 30
    assert {row_prompt(r) for r in train}.isdisjoint({row_prompt(r) for r in val})
    again = split_rows(rows, 0.1, seed=3)
    assert [r["id"] for r in again[0]] == [r["id"] for r in train]
    assert len(split_rows(rows, 0.1, seed=3, limit=50)[0]) == 50
    system = {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]}
    assert row_prompt(system) == "hello"


def test_round_two_options_default_to_round_one_behaviour() -> None:
    cfg = validate_config(_raw(), LAYA)
    assert cfg["data"]["recipe"] == {
        "drop_empty": False,
        "min_chars": 0,
        "tidy_whitespace": False,
        "duplicates": "keep",
        "max_copies": 2,
        "near_duplicates": "keep",
        "conflicts": "keep",
        "overlap": "keep",
        "balance": "none",
        "balance_ratio": 3.0,
        "too_long": "truncate",
    }
    assert (
        cfg["data"]["extra_datasets"] == []
        and cfg["mode"] == "train"
        and cfg["after"] == {"evaluate": None, "keep_checkpoints": "all"}
    )
    hyper = cfg["hyper"]
    assert (hyper["label_smoothing"], hyper["class_weights"], hyper["freeze_layers"], hyper["optimizer"]) == (
        0.0,
        "none",
        0,
        "adamw",
    )
    assert (hyper["stop_metric"], hyper["min_delta"]) == ("val_loss", 0.0)
    chat = validate_config(_raw(base_model="qwen3-8b"), CHAT)
    assert chat["lora"]["rslora"] is False and "label_smoothing" not in chat["hyper"]


@pytest.mark.parametrize(
    "raw, message",
    [
        (_raw(hyper={"label_smoothing": 0.5}), "label_smoothing must be between"),
        (_raw(hyper={"optimizer": "sgd"}), "optimizer must be one of"),
        (_raw(hyper={"freeze_layers": 1.5}), "whole number"),
        (_raw(data={"recipe": {"duplicates": "all"}}), "recipe duplicates must be one of"),
        (_raw(data={"recipe": {"nope": 1}}), "unknown recipe setting"),
        (_raw(data={"recipe": {"drop_empty": "yes"}}), "true or false"),
        (_raw(data={"recipe": {"balance_ratio": 0.5}}), "balance_ratio must be between"),
        (_raw(data={"extra_datasets": [{"dataset_id": "tickets"}]}), "different from the main dataset"),
        (_raw(data={"extra_datasets": [{"dataset_id": "x", "weight": 50}]}), "weight must be between"),
        (_raw(after={"evaluate": "train"}), "after.evaluate must be"),
        (_raw(mode="sweep"), "mode must be one of"),
        (_raw(mode="lr_find"), "lr_range scheduler is for mode lr_find"),
    ],
)
def test_round_two_validation(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_config(raw, LAYA)


def test_chat_models_reject_laya_only_settings_and_lr_find_is_self_contained() -> None:
    with pytest.raises(ValueError, match="apply to Laya models only"):
        validate_config(_raw(base_model="qwen3-8b", hyper={"class_weights": "balanced"}), CHAT)
    find = validate_config(_raw(mode="lr_find", hyper={"scheduler": "lr_range"}), LAYA)
    assert find["lr_find"] == {"lr_find_steps": 100, "lr_find_min": 1e-7, "lr_find_max": 1e-2}
    assert find["after"] == {"evaluate": None, "keep_checkpoints": "best"}
    lora = validate_config(_raw(base_model="qwen3-8b", lora={"targets": ["q_proj", "v_proj"]}), CHAT)
    assert lora["lora"]["targets"] == ["q_proj", "v_proj"]
    with pytest.raises(ValueError, match="targets must be"):
        validate_config(_raw(base_model="qwen3-8b", lora={"targets": "everything"}), CHAT)
