# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Training experiments, presets, compare, clean checkpoints, lr-find, run detail additions, auto-evaluate, CLI."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from compare_helpers import make_run
from fastapi.testclient import TestClient
from training_helpers import finished_run, make_lab

from dgx_lab.api.app import create_app
from dgx_lab.cli import main
from dgx_lab.jobs import active_job, get_job
from dgx_lab.training import experiment, store
from dgx_lab.training.config import validate_config
from dgx_lab.training.data import build_training_rows

BASE = {
    "name": "exp",
    "base_model": "laya",
    "trainer": "stub",
    "dataset_id": "tickets",
    "data": {"limit": 64},
    "hyper": {"epochs": 1, "micro_batch": 4, "grad_accum": 2},
    "stub": {"delay_s": 0.0},
}
SLOW = {**BASE, "stub": {"delay_s": 0.15}, "hyper": {"epochs": 4, "micro_batch": 4, "grad_accum": 2}}
ACTIVE = {"queued", "running"}


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = make_lab(tmp_path, monkeypatch)
    yield root
    end = time.time() + 20
    while (active_job(store.TRAIN_RESOURCE) or active_job("pipeline")) and time.time() < end:
        time.sleep(0.1)


@pytest.fixture()
def api(lab: Path) -> TestClient:
    return TestClient(create_app(serve_frontend=False))


def _post(api: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    response = api.post("/api/training/experiments", json=body)
    assert response.status_code == 200, response.text
    return response.json()["experiment"]


def _wait_exp(api: TestClient, exp_id: str, timeout: float = 60.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        exp = api.get(f"/api/training/experiments/{exp_id}").json()
        if exp["state"] not in ACTIVE:
            return exp
        time.sleep(0.1)
    raise AssertionError("experiment did not finish")


def _wait_run(lab: Path, run_id: str, timeout: float = 30.0) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        status = store.read_status(run_id, lab)
        if status["state"] not in ACTIVE:
            return status
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def _states(exp: dict[str, Any]) -> list[str]:
    return [variant["state"] for variant in exp["variants"]]


# Expansion


def test_grid_expands_to_the_cross_product_with_readable_labels() -> None:
    variants = experiment.expand({"grid": {"hyper.lr_head": [5e-05, 1e-4], "laya.group_size": [4, 8]}})
    assert [v["label"] for v in variants] == [
        "lr_head=5e-05, group_size=4",
        "lr_head=5e-05, group_size=8",
        "lr_head=0.0001, group_size=4",
        "lr_head=0.0001, group_size=8",
    ]
    assert variants[1]["overrides"] == {"hyper": {"lr_head": 5e-05}, "laya": {"group_size": 8}}
    deep = experiment.expand({"grid": {"data.recipe.duplicates": ["one", "cap"]}})
    assert deep[0]["overrides"] == {"data": {"recipe": {"duplicates": "one"}}}


def test_seeds_and_explicit_variants() -> None:
    seeds = experiment.expand({"seeds": [1, 2, 3]})
    assert [v["label"] for v in seeds] == ["seed 1", "seed 2", "seed 3"]
    assert seeds[1]["overrides"] == {"data": {"seed": 2}}
    variants = experiment.expand(
        {
            "variants": [
                {"label": "wide", "overrides": {"lora": {"rank": 64}}},
                {"overrides": {"hyper": {"epochs": 3}}},
            ]
        }
    )
    assert [v["label"] for v in variants] == ["wide", "epochs=3"]


def test_the_variant_cap_and_exactly_one_source() -> None:
    with pytest.raises(ValueError, match="at most 12|limit is 12"):
        experiment.expand({"seeds": list(range(13))})
    with pytest.raises(ValueError, match="limit is 12"):
        experiment.expand(
            {"grid": {"hyper.lr_head": [1e-5, 2e-5, 3e-5, 4e-5], "laya.group_size": [2, 3, 4, 5]}}
        )
    assert len(experiment.expand({"seeds": list(range(12))})) == 12
    with pytest.raises(ValueError, match="exactly one"):
        experiment.expand({"seeds": [1], "grid": {"hyper.lr_head": [1e-5]}})
    with pytest.raises(ValueError, match="exactly one"):
        experiment.expand({})


def test_deep_merge_keeps_the_base_untouched() -> None:
    base = {"hyper": {"epochs": 1, "lr_head": 1e-4}, "name": "x"}
    merged = experiment.deep_merge(base, {"hyper": {"lr_head": 5e-5}})
    assert merged["hyper"] == {"epochs": 1, "lr_head": 5e-5} and base["hyper"]["lr_head"] == 1e-4


# Running


def test_invalid_variant_rejects_the_whole_request(api: TestClient, lab: Path) -> None:
    response = api.post(
        "/api/training/experiments",
        json={
            "name": "exp",
            "config": BASE,
            "variants": [
                {"label": "fine", "overrides": {}},
                {"label": "zero epochs", "overrides": {"hyper": {"epochs": 0}}},
            ],
        },
    )
    assert response.status_code == 400 and "zero epochs" in response.json()["detail"]
    assert api.get("/api/training/experiments").json() == [] and api.get("/api/training/runs").json() == []
    unknown = api.post(
        "/api/training/experiments", json={"name": "exp", "config": BASE, "seeds": [1], "stop_server": False}
    )
    assert unknown.status_code == 200
    _wait_exp(api, unknown.json()["experiment"]["id"])
    missing = api.post(
        "/api/training/experiments",
        json={"name": "exp", "config": {**BASE, "dataset_id": "nope"}, "seeds": [1]},
    )
    assert missing.status_code == 404 and "seed 1" in missing.json()["detail"]


def test_variants_run_one_after_another(api: TestClient, lab: Path) -> None:
    started = api.post(
        "/api/training/experiments", json={"name": "exp", "config": BASE, "seeds": [1, 2, 3]}
    ).json()
    assert started["job"]["kind"] == "train-experiment" and started["job"]["resource"] == "gpu"
    exp = _wait_exp(api, started["experiment"]["id"])
    assert exp["state"] == "succeeded" and _states(exp) == ["succeeded"] * 3 and exp["current"] is None
    assert [v["name"] for v in exp["variants"]] == ["exp-1", "exp-2", "exp-3"]
    runs = exp["runs"]
    assert [r["id"] for r in runs] == exp["run_ids"] and [r["name"] for r in runs] == [
        "exp-1",
        "exp-2",
        "exp-3",
    ]
    assert [r["variant"] for r in runs] == ["seed 1", "seed 2", "seed 3"] and {
        r["experiment_id"] for r in runs
    } == {exp["id"]}
    assert all(r["state"] == "succeeded" for r in runs)
    spans = [
        (store.read_status(r["id"], lab)["started_at"], store.read_status(r["id"], lab)["finished_at"])
        for r in runs
    ]
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(2))  # never two at once
    assert [store.read_config(r["id"], lab)["config"]["data"]["seed"] for r in runs] == [1, 2, 3]
    assert store.read_config(runs[0]["id"], lab)["provenance"]["experiment"] == {
        "id": exp["id"],
        "label": "seed 1",
    }
    assert [e["id"] for e in api.get("/api/training/experiments").json()] == [exp["id"]]
    assert api.post(f"/api/training/experiments/{exp['id']}/cancel").status_code == 409


def test_names_do_not_clash_with_earlier_experiments(api: TestClient, lab: Path) -> None:
    first = _wait_exp(api, _post(api, {"name": "exp", "config": BASE, "seeds": [1]})["id"])
    second = _wait_exp(api, _post(api, {"name": "exp", "config": BASE, "seeds": [1, 2]})["id"])
    assert [v["name"] for v in first["variants"] + second["variants"]] == ["exp-1", "exp-2", "exp-3"]


def test_stopping_cancels_the_current_run_and_the_rest(api: TestClient, lab: Path) -> None:
    exp = _post(api, {"name": "exp", "config": SLOW, "seeds": [1, 2, 3]})
    run_id = None
    end = time.time() + 60
    while time.time() < end:
        exp = api.get(f"/api/training/experiments/{exp['id']}").json()
        run_id = exp["current"]
        if run_id and store.read_status(run_id, lab).get("step", 0) >= 3:
            break
        time.sleep(0.05)
    cancelled = api.post(f"/api/training/experiments/{exp['id']}/cancel")
    assert cancelled.status_code == 200
    final = _wait_exp(api, exp["id"])
    assert final["state"] == "cancelled" and _states(final) == ["cancelled"] * 3
    assert final["run_ids"] == [run_id] and final["runs"][0]["state"] == "cancelled"
    assert (
        store.run_path(run_id, lab) / "checkpoints" / "last"
    ).exists()  # it checkpointed, so it can be resumed


def test_a_failing_variant_does_not_stop_the_rest(api: TestClient, lab: Path) -> None:
    exp = _post(
        api,
        {
            "name": "exp",
            "config": BASE,
            "variants": [
                {"label": "ok-1", "overrides": {}},
                {"label": "breaks", "overrides": {"stub": {"delay_s": "oops"}}},
                {"label": "ok-2", "overrides": {}},
            ],
        },
    )
    final = _wait_exp(api, exp["id"])
    assert final["state"] == "failed" and _states(final) == ["succeeded", "failed", "succeeded"]
    assert [r["state"] for r in final["runs"]] == ["succeeded", "failed", "succeeded"]
    assert final["variants"][1]["error"]


def test_a_variant_that_cannot_start_ends_the_experiment(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dgx_lab.training import runner

    real, calls = runner.check_startable, []

    def flaky(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("laya has no weights on disk")
        real(*args, **kwargs)

    monkeypatch.setattr(runner, "check_startable", flaky)
    final = _wait_exp(api, _post(api, {"name": "exp", "config": BASE, "seeds": [1, 2, 3]})["id"])
    assert final["state"] == "failed" and _states(final) == ["succeeded", "failed", "cancelled"]
    assert "no weights" in final["variants"][1]["error"] and len(final["run_ids"]) == 1


def test_a_dead_job_reads_as_interrupted(lab: Path) -> None:
    created = experiment.create({"name": "exp", "config": BASE, "seeds": [1, 2]}, lab)
    experiment._update(created["id"], lab, state="running", job_id="20260101T000000-train-experiment-abcdef")
    read = experiment.read(created["id"], lab)
    assert read["state"] == "interrupted" and _states(read) == ["interrupted", "interrupted"]


def test_experiment_error_codes(api: TestClient, lab: Path) -> None:
    assert api.get("/api/training/experiments/20260101T000000Z-abcdef12").status_code == 404
    assert api.get("/api/training/experiments/bad").status_code == 400
    assert api.post("/api/training/experiments/20260101T000000Z-abcdef12/cancel").status_code == 404
    both = api.post(
        "/api/training/experiments",
        json={"name": "exp", "config": BASE, "seeds": [1], "grid": {"hyper.epochs": [1]}},
    )
    assert both.status_code == 400
    too_many = api.post(
        "/api/training/experiments", json={"name": "exp", "config": BASE, "seeds": list(range(13))}
    )
    assert too_many.status_code == 400 and "12" in too_many.json()["detail"]
    nameless = api.post("/api/training/experiments", json={"name": " ", "config": BASE, "seeds": [1]})
    assert nameless.status_code == 400
    exp = _post(api, {"name": "exp", "config": SLOW, "seeds": [1]})
    busy = api.post("/api/training/experiments", json={"name": "other", "config": BASE, "seeds": [1]})
    assert busy.status_code == 409
    api.post(f"/api/training/experiments/{exp['id']}/cancel")
    _wait_exp(api, exp["id"])


# Presets


def test_presets_keep_only_reusable_settings(api: TestClient, lab: Path) -> None:
    config = {
        **BASE,
        "hyper": {"lr_head": 5e-5, "epochs": 3},
        "laya": {"group_size": 8},
        "data": {
            "limit": 10,
            "seed": 7,
            "recipe": {"duplicates": "one"},
            "extra_datasets": [{"dataset_id": "other"}],
        },
        "after": {"evaluate": "test"},
    }
    made = api.post(
        "/api/training/presets", json={"name": "My Preset", "description": "short", "config": config}
    )
    assert made.status_code == 200, made.text
    preset = made.json()
    assert preset["id"] == "my-preset" and set(preset["settings"]) == {"hyper", "laya", "data", "after"}
    assert preset["settings"]["data"] == {
        "recipe": {"duplicates": "one"},
        "extra_datasets": [{"dataset_id": "other", "limit": None, "weight": 1.0}],
    }
    assert preset["settings"]["hyper"] == {"lr_head": 5e-5, "epochs": 3} and "name" not in preset["settings"]
    again = api.post(
        "/api/training/presets", json={"name": "My Preset", "config": {"lora": {"rank": 8}}}
    ).json()
    assert again["id"] == "my-preset-2"
    listing = api.get("/api/training/presets").json()
    assert {p["id"] for p in listing} == {"my-preset", "my-preset-2"} and set(listing[0]) == {
        "id",
        "name",
        "description",
        "created_at",
    }
    assert api.get("/api/training/presets/my-preset").json()["settings"] == preset["settings"]
    assert api.delete("/api/training/presets/my-preset").json() == {"deleted": True}
    assert api.get("/api/training/presets/my-preset").status_code == 404
    assert api.delete("/api/training/presets/my-preset").status_code == 404
    assert api.get("/api/training/presets/Bad Id").status_code == 400


def test_presets_reject_unknown_keys_and_empty_settings(api: TestClient) -> None:
    def post(config: dict[str, Any]) -> Any:
        return api.post("/api/training/presets", json={"name": "p", "config": config})

    assert post({"hyper": {"nope": 1}}).status_code == 400
    assert post({"hyper": {"epochs": 0}}).status_code == 400
    assert post({"data": {"recipe": {"unknown": 1}}}).status_code == 400
    assert post({"after": {"evaluate": "train"}}).status_code == 400
    assert post({"name": "x", "base_model": "laya"}).status_code == 400
    assert (
        api.post("/api/training/presets", json={"name": " ", "config": {"hyper": {"epochs": 2}}}).status_code
        == 400
    )


# Compare


def _tweak(lab: Path, run_id: str, **hyper: Any) -> None:
    path = store.run_path(run_id, lab) / "config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["config"]["hyper"].update(hyper)
    path.write_text(json.dumps(saved), encoding="utf-8")


def test_compare_lists_only_differing_settings_and_both_curves(api: TestClient, lab: Path) -> None:
    a, b = finished_run(lab, name="run-a"), finished_run(lab, name="tuned-real")
    _tweak(lab, b, lr_head=5e-5)
    make_run(lab, "tuned-real", "tickets", 0.9, split="test")
    make_run(
        lab,
        "tuned-real",
        "tickets",
        0.95,
        split="test",
        created_at="2026-02-01T00:00:00+00:00",
        metrics={"n": 50},
    )
    body = api.get("/api/training/compare", params={"ids": f"{a},{b}"}).json()
    assert [r["id"] for r in body["runs"]] == [a, b]
    assert body["diff"] == [{"path": "hyper.lr_head", "label": "lr head", "values": {a: 1e-4, b: 5e-5}}]
    assert (
        set(body["curves"]) == {a, b}
        and len(body["curves"][a]["steps"]) == 3
        and body["curves"][a]["evals"] == []
    )
    first, second = body["runs"]
    assert (
        first["test"] is None
        and first["settings_label"].startswith("Full fine-tune")
        and first["seconds"] == 250.0
    )
    assert (
        second["test"]["value"] == 0.95
        and second["test"]["metric"] == "exact_match"
        and second["test"]["run_id"]
    )
    assert set(first) == {
        "id",
        "name",
        "summary",
        "settings_label",
        "best",
        "seconds",
        "energy_j",
        "peak_mem_gb",
        "test",
    }


def test_compare_checks_ids(api: TestClient, lab: Path) -> None:
    a = finished_run(lab, name="run-a")
    assert api.get("/api/training/compare", params={"ids": a}).status_code == 400
    assert api.get("/api/training/compare").status_code == 400
    many = [finished_run(lab, name=f"r-{i}") for i in range(7)]
    assert api.get("/api/training/compare", params={"ids": ",".join(many[:6])}).status_code == 200
    assert api.get("/api/training/compare", params={"ids": ",".join(many)}).status_code == 400
    assert (
        api.get("/api/training/compare", params={"ids": f"{a},20260101T000000Z-abcdef12"}).status_code == 404
    )
    assert api.get("/api/training/compare", params={"ids": f"{a},nonsense"}).status_code == 400


# Clean checkpoints


def test_clean_keeps_the_best_checkpoint(api: TestClient, lab: Path) -> None:
    run_id = api.post(
        "/api/training/runs",
        json={
            "config": {**BASE, "name": "cleanme", "hyper": {"epochs": 3, "micro_batch": 4, "grad_accum": 2}}
        },
    ).json()["run"]["id"]
    _wait_run(lab, run_id)
    folder = store.run_path(run_id, lab) / "checkpoints"
    for item in folder.iterdir():
        (item / "w.bin").write_bytes(b"x" * 1_000_000)
    best = f"step-{store.read_status(run_id, lab)['best']['step']}"
    names = sorted(p.name for p in folder.iterdir())
    assert len(names) == 3 and best in names
    preview = api.post(f"/api/training/runs/{run_id}/clean", json={"preview": True}).json()
    assert preview["removed"] == [n for n in names if n != best] and preview["freed_mb"] == 2.0
    assert sorted(p.name for p in folder.iterdir()) == names  # preview only measures
    done = api.post(f"/api/training/runs/{run_id}/clean", json={}).json()
    assert done == preview and [p.name for p in folder.iterdir()] == [best]
    assert [c["name"] for c in store.read_result(run_id, lab)["checkpoints"]] == [best]
    assert api.post(f"/api/training/runs/{run_id}/clean").json() == {"freed_mb": 0.0, "removed": []}
    assert api.get(f"/api/training/runs/{run_id}").json()["disk_mb"] >= 1.0


def test_clean_refuses_an_active_run_and_unknown_ids(api: TestClient, lab: Path) -> None:
    run_id = api.post("/api/training/runs", json={"config": SLOW}).json()["run"]["id"]
    assert api.post(f"/api/training/runs/{run_id}/clean").status_code == 409
    assert api.post("/api/training/runs/20260101T000000Z-abcdef12/clean").status_code == 404
    assert api.post("/api/training/runs/bad/clean").status_code == 400
    api.post(f"/api/training/runs/{run_id}/cancel")
    _wait_run(lab, run_id)


# LR find and run detail


def test_lr_find_forces_the_mode_and_a_unique_name(api: TestClient, lab: Path) -> None:
    body = {
        **BASE,
        "name": "tuned-stub",
        "hyper": {"epochs": 1, "micro_batch": 4, "grad_accum": 2, "scheduler": "cosine"},
    }
    first = api.post("/api/training/lr-find", json=body)
    assert first.status_code == 200, first.text
    run = first.json()["run"]
    assert (
        run["name"] == "tuned-stub-lrfind"
        and run["mode"] == "lr_find"
        and first.json()["job"]["kind"] == "train"
    )
    config = store.read_config(run["id"], lab)["config"]
    assert (
        config["mode"] == "lr_find"
        and config["hyper"]["scheduler"] == "lr_range"
        and config["lr_find"]["lr_find_steps"] == 100
    )
    _wait_run(lab, run["id"])
    second = api.post("/api/training/lr-find", json=body).json()["run"]
    assert second["name"] == "tuned-stub-lrfind-2"
    _wait_run(lab, second["id"])
    assert api.post("/api/training/lr-find", json={**body, "name": "BAD NAME"}).status_code == 400


def test_run_detail_carries_report_disk_and_lr_find(api: TestClient, lab: Path) -> None:
    run_id = finished_run(lab)
    detail = api.get(f"/api/training/runs/{run_id}").json()
    assert detail["data_report"] is None and detail["lr_find"] is None and detail["disk_mb"] >= 0
    run_dir = store.run_path(run_id, lab)
    (run_dir / "data_report.json").write_text(json.dumps({"rows_in": {"train": 5}}), encoding="utf-8")
    lr = {"curve": [[1e-5, 1.2], [1e-4, 0.8]], "suggested_lr": 5e-5}
    (run_dir / "result.json").write_text(json.dumps({"seconds": 250.0, "lr_find": lr}), encoding="utf-8")
    (run_dir / "blob").write_bytes(b"x" * 2_000_000)
    detail = api.get(f"/api/training/runs/{run_id}").json()
    assert (
        detail["data_report"] == {"rows_in": {"train": 5}}
        and detail["lr_find"] == lr
        and detail["disk_mb"] >= 2.0
    )


# Auto-evaluate


def _fake_sweep(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "dgx_lab.api.routes_training.run_sweep",
        lambda job, **kw: calls.append(kw) or {"cells": [], "swaps": []},
    )
    return calls


def test_auto_evaluate_starts_the_batch_after_a_registered_run(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_sweep(monkeypatch)
    config = {**BASE, "name": "tuned-real", "after": {"evaluate": "test"}}  # tuned-real has a model card
    run_id = api.post("/api/training/runs", json={"config": config}).json()["run"]["id"]
    _wait_run(lab, run_id)
    end = time.time() + 10
    while not (store.read_result(run_id, lab) or {}).get("after") and time.time() < end:
        time.sleep(0.05)
    job_id = store.read_result(run_id, lab)["after"]["evaluate_job_id"]
    while get_job(job_id, lab)["status"] in ACTIVE and time.time() < end:
        time.sleep(0.05)
    assert get_job(job_id, lab)["kind"] == "sweep" and store.read_status(run_id, lab)["state"] == "succeeded"
    assert (
        len(calls) == 1
        and calls[0]["models"] == ["laya", "tuned-real"]
        and calls[0]["split"] == "test"
        and calls[0]["skip_existing"]
    )


def test_auto_evaluate_never_fails_the_run(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_sweep(monkeypatch)
    run_id = api.post(
        "/api/training/runs", json={"config": {**BASE, "name": "unregistered", "after": {"evaluate": "gold"}}}
    ).json()["run"]["id"]
    _wait_run(lab, run_id)
    end = time.time() + 10
    while not (store.read_result(run_id, lab) or {}).get("after") and time.time() < end:
        time.sleep(0.05)
    result = store.read_result(run_id, lab)
    assert store.read_status(run_id, lab)["state"] == "succeeded" and result["after"] == {
        "evaluate_job_id": None
    }
    assert (
        any("did not start" in note and "not registered" in note for note in result["notes"]) and calls == []
    )


def test_runs_without_after_evaluate_write_no_after(api: TestClient, lab: Path) -> None:
    run_id = api.post("/api/training/runs", json={"config": BASE}).json()["run"]["id"]
    _wait_run(lab, run_id)
    assert "after" not in store.read_result(run_id, lab)


def test_experiment_evaluates_each_successful_run_once_the_gpu_is_free(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_sweep(monkeypatch)
    monkeypatch.setattr(experiment, "EVAL_WAIT_S", 10.0)
    exp = _post(api, {"name": "tuned-real", "config": {**BASE, "after": {"evaluate": "test"}}, "seeds": [1]})
    final = _wait_exp(api, exp["id"])
    assert final["state"] == "succeeded" and final["variants"][0]["name"] == "tuned-real-1"
    end = time.time() + 10
    while not (store.read_result(final["run_ids"][0], lab) or {}).get("after") and time.time() < end:
        time.sleep(0.05)
    assert (
        store.read_result(final["run_ids"][0], lab)["after"]["evaluate_job_id"] is None
    )  # tuned-real-1 has no model card
    assert calls == []


# CLI


def test_cli_experiment_compare_clean(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = lab / "exp.json"
    path.write_text(json.dumps({**BASE, "seeds": [1, 2]}), encoding="utf-8")
    assert main(["train", "experiment", "--config", str(path)]) == 0
    runs = [r for r in store.list_runs(lab) if r["experiment_id"]]
    assert sorted(r["variant"] for r in runs) == ["seed 1", "seed 2"] and {r["state"] for r in runs} == {
        "succeeded"
    }
    out = capsys.readouterr().out
    assert '"state": "succeeded"' in out.rsplit('"state": "queued"', 1)[-1] or out.count('"id"') >= 2
    ids = [r["id"] for r in runs]
    assert main(["train", "compare", *ids]) == 0
    body = json.loads(capsys.readouterr().out)
    assert [d["path"] for d in body["diff"]] == ["data.seed"] and len(body["runs"]) == 2
    assert main(["train", "clean", ids[0], "--preview"]) == 0
    assert json.loads(capsys.readouterr().out) == {"freed_mb": 0.0, "removed": []}
    assert main(["train", "compare", ids[0]]) == 2
    assert main(["train", "clean", "20260101T000000Z-abcdef12"]) == 2
    nested = lab / "nested.json"
    nested.write_text(
        json.dumps({"name": "again", "config": BASE, "grid": {"data.seed": [3]}}), encoding="utf-8"
    )
    assert main(["train", "experiment", "--config", str(nested)]) == 0
    bad = lab / "bad.json"
    bad.write_text(json.dumps({**BASE, "seeds": [1], "grid": {"data.seed": [3]}}), encoding="utf-8")
    assert main(["train", "experiment", "--config", str(bad)]) == 2


# Learning curve

CURVE = {**BASE, "data": {"val_fraction": 0.2}}  # 1200 rows: 240 held back, 960 to learn from


def _config(raw: dict[str, Any], lab: Path) -> dict[str, Any]:
    return validate_config(raw, experiment._model(raw, lab))


def test_learning_curve_fractions_and_their_checks() -> None:
    variants = experiment.expand({"learning_curve": {}})
    assert [v["fraction"] for v in variants] == [0.1, 0.25, 0.5, 1.0] and [v["label"] for v in variants] == [
        "10%",
        "25%",
        "50%",
        "100%",
    ]
    assert variants[0]["overrides"] == {"data": {"fixed_val": True}, "after": {"evaluate": "test"}}
    assert [v["fraction"] for v in experiment.expand({"learning_curve": {"fractions": [1, 0.5]}})] == [
        0.5,
        1.0,
    ]
    for bad, match in [
        ([0.5], "2 to 6"),
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0], "2 to 6"),
        ([0, 1], "above 0"),
        ([0.5, 1.5], "at most 1"),
        ([0.5, 0.5], "differ"),
        (["half", 1], "above 0"),
        ([True, 1], "above 0"),
        ("0.5", "2 to 6"),
    ]:
        with pytest.raises(ValueError, match=match):
            experiment.expand({"learning_curve": {"fractions": bad}})
    with pytest.raises(ValueError, match="only set fractions"):
        experiment.expand({"learning_curve": {"sizes": [0.5, 1]}})
    with pytest.raises(ValueError, match="exactly one"):
        experiment.expand({"learning_curve": {}, "seeds": [1]})


def test_learning_curve_limits_are_exact_and_validation_stays_fixed(lab: Path) -> None:
    from dgx_lab.training.preflight import preflight

    created = experiment.create({"name": "curve", "config": CURVE, "learning_curve": {}}, lab)
    total = preflight({**CURVE, "name": "check"}, lab)["data"]["train_rows"]
    assert total == 960 and created["learning_curve"] == {
        "fractions": [0.1, 0.25, 0.5, 1.0],
        "total_rows": total,
    }
    assert [v["label"] for v in created["variants"]] == [
        "10% (96 rows)",
        "25% (240 rows)",
        "50% (480 rows)",
        "100% (960 rows)",
    ]
    assert [v["rows"] for v in created["variants"]] == [96, 240, 480, 960]
    configs = [
        _config(experiment._variant_raw(created["base_config"], v, lab), lab) for v in created["variants"]
    ]
    assert [c["data"]["limit"] for c in configs] == [96, 240, 480, None]
    assert all(c["after"]["evaluate"] == "test" and c["data"]["fixed_val"] for c in configs)
    built = [build_training_rows(c, lab) for c in configs]
    assert [len(train) for train, _, _ in built] == [96, 240, 480, 960]
    vals = [[json.dumps(row, sort_keys=True) for row in val] for _, val, _ in built]
    assert len(vals[0]) == 240 and all(v == vals[0] for v in vals)
    # a normal run with a row limit still caps validation, and its config does not gain the flag
    plain = _config({**CURVE, "name": "plain", "data": {"val_fraction": 0.2, "limit": 96}}, lab)
    assert "fixed_val" not in plain["data"] and len(build_training_rows(plain, lab)[1]) == 100
    with pytest.raises(ValueError, match="fixed_val"):
        _config({**CURVE, "name": "x", "data": {"fixed_val": "yes"}}, lab)


def test_learning_curve_with_a_preset_and_too_small_a_slice(lab: Path) -> None:
    created = experiment.create(
        {
            "name": "quick",
            "config": {**CURVE, "preset": "quick"},
            "learning_curve": {"fractions": [0.5, 1.0]},
        },
        lab,
    )
    assert "preset" not in created["base_config"] and created["learning_curve"]["total_rows"] == 500
    assert [v["overrides"]["data"].get("limit") for v in created["variants"]] == [250, None]
    with pytest.raises(ValueError, match="1%"):
        experiment.create(
            {"name": "tiny", "config": CURVE, "learning_curve": {"fractions": [0.01, 1.0]}}, lab
        )
    with pytest.raises(KeyError, match="unknown model or dataset"):
        experiment.create(
            {"name": "nope", "config": {**CURVE, "dataset_id": "nope"}, "learning_curve": {}}, lab
        )


def test_curve_verdict_rule() -> None:
    def pts(*pairs: tuple[int, float], test: bool = False) -> list[dict[str, Any]]:
        key = "test_score" if test else "val_score"
        return [{"rows": r, "val_score": 0.5, "test_score": None, key: s} for r, s in pairs]

    rising = experiment.curve_verdict(pts((100, 0.70), (250, 0.76), (500, 0.84), (1000, 0.93)))
    assert rising["trend"] == "rising" and rising["score"] == "validation"
    assert rising["text"] == "Going from 500 to 1,000 rows added +9.0 points; the curve is still rising."
    slowing = experiment.curve_verdict(
        pts((100, 0.60), (250, 0.80), (500, 0.85))
    )  # gain per row under half the step before
    assert slowing["trend"] == "flattening" and slowing["text"].endswith(
        "added +5.0 points; the curve is flattening."
    )
    small = experiment.curve_verdict(pts((500, 0.900), (1000, 0.905)))
    assert small["trend"] == "flattening" and "+0.5 points" in small["text"]
    assert experiment.curve_verdict(pts((500, 0.80), (1000, 0.86)))["trend"] == "rising"
    assert experiment.curve_verdict(pts((500, 0.80), (1000, 0.78)))["text"].startswith(
        "Going from 500 to 1,000 rows added -2.0 points"
    )
    test = experiment.curve_verdict(pts((500, 0.80), (1000, 0.90), test=True))
    assert test["score"] == "test" and test["trend"] == "rising"
    assert experiment.curve_verdict(pts((500, 0.80)))["trend"] is None
    assert experiment.curve_verdict([])["text"].startswith("The verdict needs")


def test_curve_endpoint_lists_points_by_rows(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp = _post(api, {"name": "curve", "config": CURVE, "learning_curve": {"fractions": [1.0, 0.25]}})
    assert exp["learning_curve"]["fractions"] == [0.25, 1.0]
    final = _wait_exp(api, exp["id"])
    assert final["state"] == "succeeded" and [r["variant"] for r in final["runs"]] == [
        "25% (240 rows)",
        "100% (960 rows)",
    ]
    monkeypatch.setattr(
        "dgx_lab.training.compare.tuned_test",
        lambda config, lab: (
            {"value": 0.9, "metric": "accuracy", "run_id": "x"} if config["data"]["limit"] is None else None
        ),
    )
    body = api.get(f"/api/training/experiments/{exp['id']}/curve").json()
    points = body["points"]
    assert [p["rows"] for p in points] == [240, 960] and [p["fraction"] for p in points] == [0.25, 1.0]
    assert [p["run_id"] for p in points] == final["run_ids"] and [p["test_score"] for p in points] == [
        None,
        0.9,
    ]
    assert all(
        p["val_loss"] is not None and p["val_score"] is not None and p["seconds"] is not None for p in points
    )
    assert body["score"] == "validation" and body["trend"] in {"rising", "flattening"}
    assert body["verdict"].startswith("Going from 240 to 960 rows added")
    seeds = _wait_exp(api, _post(api, {"name": "other", "config": BASE, "seeds": [1]})["id"])
    assert api.get(f"/api/training/experiments/{seeds['id']}/curve").status_code == 400
    assert api.get("/api/training/experiments/20260101T000000Z-abcdef12/curve").status_code == 404
    bad = api.post(
        "/api/training/experiments",
        json={"name": "c", "config": CURVE, "learning_curve": {"fractions": [0.5]}},
    )
    assert bad.status_code == 400 and "2 to 6" in bad.json()["detail"]


def test_cli_passes_a_learning_curve_through(lab: Path) -> None:
    path = lab / "curve.json"
    path.write_text(
        json.dumps({**CURVE, "name": "cli-curve", "learning_curve": {"fractions": [0.5, 1.0]}}),
        encoding="utf-8",
    )
    assert main(["train", "experiment", "--config", str(path)]) == 0
    found = experiment.list_experiments(lab)[0]
    assert found["learning_curve"]["total_rows"] == 960 and [v["rows"] for v in found["variants"]] == [
        480,
        960,
    ]
