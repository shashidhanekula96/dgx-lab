# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Training preflight: every blocker and warning, leak detection, and the estimate arithmetic."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from training_helpers import RAW, finished_run, make_lab, read_split, rewrite_split

from dgx_lab.training import preflight as preflight_module
from dgx_lab.training.preflight import HEURISTIC_S_PER_STEP, preflight


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_lab(tmp_path, monkeypatch)


def _check(lab: Path, **extra: Any) -> dict[str, Any]:
    return preflight({**RAW, **extra}, lab)


def _texts(result: dict[str, Any], level: str) -> str:
    return " | ".join(item["text"] for item in result["warnings"] if item["level"] == level)


def _issue(result: dict[str, Any], issue_id: str) -> dict[str, Any] | None:
    return next((item for item in result["issues"] if item["id"] == issue_id), None)


def test_clean_config_and_estimate_arithmetic(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preflight_module, "_system_memory_gb", lambda: 119.0)
    result = _check(lab)
    assert result["ok"] and result["blockers"] == [] and result["warnings"] == []
    assert result["config"]["trainer"] == "laya"
    data = result["data"]
    assert (data["train_rows"], data["val_rows"]) == (1140, 60)
    assert sorted(data["labels"]) == ["billing", "tech"] and sum(data["labels"].values()) == 1140
    assert data["imbalance"] == round(max(data["labels"].values()) / 1140, 4) < 0.55
    assert data["duplicate_share"] == 0 and data["leak"] == {"test": 0, "gold": 0}
    assert (
        data["length"]["p50"] > 0 and data["length"]["p50"] <= data["length"]["p95"] <= data["length"]["max"]
    )
    est = result["estimate"]
    assert (est["effective_batch"], est["steps_per_epoch"], est["total_steps"]) == (64, 18, 36)
    # 0.42 B params x 16 B + activations (8 x 512 tokens) + 2 GB context
    assert est["memory_gb"] == 9.0 and est["fits"] is True and est["gpu_total_gb"] == 119.0
    assert est["time_basis"] == "heuristic"
    assert est["time_s"] == round(
        HEURISTIC_S_PER_STEP["laya"]["s_per_step"] * 36 + 10 + 2 * 5 + 20
    )  # steps + load + 2 evals + finish
    assert est["overhead_s"] == 10 + 2 * 5 + 20


def test_measured_time_beats_the_heuristic(lab: Path) -> None:
    finished_run(lab, name="past-a", seconds=250, total_steps=100)  # 2.5 s/step
    finished_run(
        lab, name="past-b", base="other-base", seconds=1000, total_steps=100
    )  # a different base is ignored
    est = _check(lab)["estimate"]
    assert est["time_basis"] == "measured" and est["time_s"] == round(
        2.5 * 36 + 40
    )  # 2.5 s/step from the run's own step lines


def test_lora_estimate_uses_params_and_batch(lab: Path) -> None:
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    result = _check(lab, base_model="qwen3-8b")
    assert result["ok"], result["blockers"]
    est = result["estimate"]
    assert est["effective_batch"] == 16 and est["memory_gb"] == 20.5  # 8.2 x 2 + 2.1 + 2
    overhead = 95 + 3 * 22 + 300  # load + 3 epochs of validation + merge
    assert est["time_s"] == round(2.2 * (8.2 / 8.0) * est["total_steps"] + overhead)


def test_bad_config_is_a_blocker_not_an_error(lab: Path) -> None:
    result = _check(lab, hyper={"epochs": 0})
    assert not result["ok"] and "epochs must be between" in result["blockers"][0] and result["config"] is None
    assert result["estimate"]["total_steps"] is None
    assert not preflight("nope", lab)["ok"]
    assert "Unknown base model" in _check(lab, base_model="ghost")["blockers"][0]
    assert any("Unknown dataset" in b for b in _check(lab, dataset_id="ghost")["blockers"])


def test_blockers(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert any("already exists" in b for b in _check(lab, name="qwen3-8b")["blockers"])
    assert any("no weights" in b for b in _check(lab, base_model="qwen3-8b")["blockers"])
    assert any("cannot be trained" in b for b in _check(lab, base_model="jev-9b")["blockers"])
    big = _check(lab, hyper={"micro_batch": 256, "max_len": 8192})
    assert any("GB but the GPU has" in b for b in big["blockers"]) and big["estimate"]["fits"] is False

    monkeypatch.setattr(
        "dgx_lab.training.preflight.package_status", lambda: {"peft": None, "accelerate": None, "laya": None}
    )
    missing = _check(lab)["blockers"]
    assert any("laya" in b and "uv sync --extra decision --extra train" in b for b in missing)
    monkeypatch.setattr(
        "dgx_lab.training.preflight.package_status", lambda: {"peft": "1", "accelerate": None, "laya": "1"}
    )
    assert _check(lab)["ok"]  # Laya does not need peft or accelerate

    monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": "qwen3-8b"})
    serving = _check(lab)["blockers"]
    assert any("qwen3-8b is being served" in b and "stop_server" in b for b in serving)
    monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": None})
    monkeypatch.setattr("dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": True})
    assert any("score is running" in b for b in _check(lab)["blockers"])
    monkeypatch.setattr("dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": False})
    monkeypatch.setattr(
        "dgx_lab.training.store.active_run", lambda root=None: {"id": "20260101T000000Z-aaaaaaaa"}
    )
    assert any("already using the GPU" in b for b in _check(lab)["blockers"])


def test_unsupported_task_and_missing_weights_for_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = make_lab(tmp_path, monkeypatch, rows=200, task="extract")
    assert any("laya training does not support extract" in b for b in preflight(RAW, other)["blockers"])
    shutil.rmtree(other / "models" / "laya")
    assert any("no weights" in b for b in preflight(RAW, other)["blockers"])


def test_leak_is_counted_and_named(lab: Path) -> None:
    train, _ = _train_rows(lab)
    test = read_split(lab, "test")
    for row, source in zip(test[:30], train, strict=False):
        row["messages"] = source["messages"]
    rewrite_split(lab, "test", test)
    result = _check(lab)
    assert result["data"]["leak"] == {"test": 30, "gold": 0}
    overlap = _issue(result, "overlap")  # leaks are an issue with a fix now, not a warning
    assert (
        overlap
        and overlap["severity"] == "warn"
        and overlap["count"] == 30
        and overlap["recommended"] == "drop_from_train"
    )
    assert "30 test" in overlap["title"] and "0 gold" in overlap["title"] and "30 of 2400" in overlap["title"]
    assert not any("test" in item["text"] and "gold" in item["text"] for item in result["warnings"])
    fixed = _check(lab, data={"recipe": {"overlap": "drop_from_train"}})
    assert (
        fixed["data"]["leak"] == {"test": 0, "gold": 0}
        and fixed["data"]["train_rows"] + fixed["data"]["val_rows"] == 1170
    )
    # under 1% is information, not a warning
    for row in test[:30]:
        row["messages"] = [{"role": "user", "content": row["messages"][0]["content"] + " x"}]
    for row, source in zip(test[:3], train, strict=False):
        row["messages"] = source["messages"]
    rewrite_split(lab, "test", test)
    small = _check(lab)
    assert small["data"]["leak"]["test"] == 3 and _issue(small, "overlap")["severity"] == "info"
    assert "3 test and 0 gold" in _issue(small, "overlap")["title"]


def _train_rows(lab: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from dgx_lab.training.config import validate_config
    from dgx_lab.training.data import load_training_rows

    return load_training_rows(validate_config(RAW, {"engine": "laya"}), lab)


def test_imbalance_and_duplicates(lab: Path) -> None:
    rows = read_split(lab, "train")
    for i, row in enumerate(rows):
        row["reference"] = "billing" if i % 10 else "tech"
        if i % 2:
            row["messages"] = rows[0]["messages"]
    rewrite_split(lab, "train", rows)
    result = _check(lab)
    assert result["data"]["imbalance"] > 0.8 and result["data"]["duplicate_share"] > 0.3
    balance = _issue(result, "balance")  # imbalance is an issue with a fix now, not a warning
    assert (
        balance and balance["severity"] == "warn" and balance["recommended"] == "none"
    )  # capping 9:1 would drop most rows
    assert "'billing' is" in balance["title"] and "always guessing" in balance["title"]
    assert _issue(result, "duplicates")["recommended"] == "one" and "always guessing" not in _texts(
        result, "warn"
    )


def test_small_data_and_settings_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = make_lab(tmp_path, monkeypatch, rows=100)
    result = preflight(
        {
            **RAW,
            "hyper": {
                "micro_batch": 64,
                "grad_accum": 2,
                "eval_every": 1000,
                "lr_head": 5e-3,
                "lr_encoder": 1e-7,
            },
        },
        small,
    )
    text = _texts(result, "warn")
    assert "Only 95 training rows for a batch of 128" in text
    small_val = _issue(result, "validation_small")  # an issue with a val_fraction fix now, not a warning
    assert (
        small_val and small_val["severity"] == "warn" and "Validation has only 5 rows" in small_val["title"]
    )
    assert small_val["fixes"][0]["target"] == "data" and small_val["fixes"][0]["setting"] == {
        "val_fraction": 0.15
    }
    assert "Validation has only" not in text
    assert "eval_every is 1000 but the run has only 2 steps" in text
    assert "lr_head 0.005 is high" in text and "lr_encoder 1e-07 is low" in text


def test_quick_check_hint_for_long_runs(lab: Path) -> None:
    long = _check(lab, hyper={"epochs": 50})
    assert long["estimate"]["time_s"] > 1800 and "Quick check" in _texts(long, "info")
    quick = _check(lab, hyper={"epochs": 50}, preset="quick")
    assert quick["config"]["data"]["limit"] == 500 and quick["config"]["hyper"]["epochs"] == 1
    assert "Quick check" not in _texts(quick, "info")
    assert "unknown preset" in _check(lab, preset="nope")["blockers"][0]


def test_laya_needs_the_labels_listed_in_the_prompt() -> None:
    from dgx_lab.training.preflight import _choice_problem

    good = {
        "messages": [{"role": "user", "content": "Reply with exactly one category from: a, b.\n\nx"}],
        "reference": "a",
    }
    bare = {"messages": [{"role": "user", "content": "Classify this ticket"}], "reference": "a"}
    assert _choice_problem([good] * 10, "d") is None
    problem = _choice_problem([bare] * 10, "d")
    assert problem and "d: only 0 of 10" in problem and "LoRA" in problem
    assert _choice_problem(
        [{**good, "reference": "zzz"}] * 10, "d"
    )  # the right answer is not among the options
