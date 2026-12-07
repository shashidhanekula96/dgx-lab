# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Per-class report (training/classes.py and /classes) and deleting a run together with the model it registered."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from compare_helpers import make_run
from fastapi.testclient import TestClient
from training_helpers import finished_run, make_lab

from dgx_lab.api.app import create_app
from dgx_lab.catalog import list_models, models_config_dir
from dgx_lab.training import store
from dgx_lab.training.classes import class_report, compare_classes


def _rows(*spec: tuple[str, str, int]) -> list[dict[str, Any]]:
    """Scored rows from ``(gold, predicted, copies)``; ids are stable so base and tuned pair up."""
    out = []
    for gold, pred, copies in spec:
        out += [{"gold_label": gold, "pred_label": pred} for _ in range(copies)]
    return [
        {
            **row,
            "id": f"c{i}",
            "ok": row["gold_label"] == row["pred_label"],
            "exact": row["gold_label"] == row["pred_label"],
            "f1": 1.0 if row["gold_label"] == row["pred_label"] else 0.0,
        }
        for i, row in enumerate(out)
    ]


TUNED = _rows(
    ("a", "a", 3), ("a", "b", 1), ("b", "b", 2), ("b", "a", 2), ("c", "a", 1), ("c", "", 1), ("", "a", 1)
)
BASE = _rows(("a", "a", 4), ("b", "a", 4), ("c", "a", 2), ("", "a", 1))


def test_class_report_exact_numbers() -> None:
    report = class_report(TUNED)
    assert report["n"] == 10  # the row without a gold label is skipped
    assert report["accuracy"] == 0.5
    by = {item["label"]: item for item in report["labels"]}
    assert by["a"] == {"label": "a", "support": 4, "precision": 0.5, "recall": 0.75, "f1": pytest.approx(0.6)}
    assert (
        by["b"]["support"] == 4 and by["b"]["precision"] == pytest.approx(2 / 3) and by["b"]["recall"] == 0.5
    )
    assert by["b"]["f1"] == pytest.approx(4 / 7)
    assert by["c"] == {"label": "c", "support": 2, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert report["macro_f1"] == pytest.approx((0.6 + 4 / 7) / 3)
    assert [item["label"] for item in report["labels"]] == ["c", "b", "a"]  # worst first
    assert report["confused"] == [
        {"true": "b", "predicted": "a", "count": 2},
        {"true": "a", "predicted": "b", "count": 1},
        {"true": "c", "predicted": "", "count": 1},  # an unreadable answer counts as wrong
        {"true": "c", "predicted": "a", "count": 1},
    ]


def test_class_report_reads_raw_answers_and_caps_confusions() -> None:
    raw = [
        {"reference": "Billing_Plan", "prediction": "billing plan"},
        {"reference": "Billing_Plan", "prediction": "other"},
    ]
    report = class_report(raw)
    assert report["labels"][0]["label"] == "billing plan" and report["accuracy"] == 0.5
    many = _rows(*[(f"x{i}", f"y{i}", i + 1) for i in range(12)])
    assert len(class_report(many)["confused"]) == 10 and class_report(many)["confused"][0]["count"] == 12
    assert class_report([]) == {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "labels": [], "confused": []}


def test_compare_classes_orders_by_the_tuned_model() -> None:
    both = compare_classes(TUNED, BASE)
    assert both["worst_first"] == ["c", "b", "a"]
    assert both["tuned"]["accuracy"] == 0.5 and both["base"]["accuracy"] == 0.4
    base = {item["label"]: item for item in both["base"]["labels"]}
    assert base["a"]["recall"] == 1.0 and base["a"]["precision"] == 0.4 and base["b"]["f1"] == 0.0
    assert both["base"]["macro_f1"] == pytest.approx((2 * 0.4 / 1.4) / 3)
    assert (
        both["confused"][0] == {"true": "b", "predicted": "a", "count": 2} and "confused" not in both["tuned"]
    )


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_lab(tmp_path, monkeypatch)


@pytest.fixture()
def api(lab: Path) -> TestClient:
    return TestClient(create_app(serve_frontend=False))


def test_classes_route(api: TestClient, lab: Path) -> None:
    run_id = finished_run(lab, name="tuned-real")
    url = f"/api/training/runs/{run_id}/classes"
    waiting = api.get(url).json()
    assert waiting == {
        "ready": False,
        "labels": True,
        "reason": "Score the base and tuned model on test first",
    }
    make_run(lab, "laya", "tickets", 0.4, split="test", metrics={"n": 10}, cases=BASE)
    make_run(lab, "tuned-real", "tickets", 0.5, split="test", metrics={"n": 10}, cases=TUNED)
    body = api.get(url).json()
    assert body["ready"] and body["split"] == "test" and body["worst_first"] == ["c", "b", "a"]
    assert body["tuned"]["model_id"] == "tuned-real" and body["base"]["model_id"] == "laya"
    assert body["tuned"]["accuracy"] == 0.5 and body["base"]["accuracy"] == 0.4
    assert body["confused"][0] == {"true": "b", "predicted": "a", "count": 2}
    assert api.get(url, params={"split": "gold"}).json()["ready"] is False
    assert api.get(url, params={"split": "train"}).status_code == 400
    assert api.get("/api/training/runs/20990101T000000Z-00000000/classes").status_code == 404


def test_classes_route_needs_a_labelling_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = make_lab(tmp_path, monkeypatch, task="summarize")
    run_id = finished_run(lab, name="tuned-real")
    body = TestClient(create_app(serve_frontend=False)).get(f"/api/training/runs/{run_id}/classes").json()
    assert (
        body["ready"] is False
        and body["labels"] is False
        and "categorize or route" in body["reason"]
        and "summarize" in body["reason"]
    )


def _made(
    lab: Path, name: str = "made-a", *, made_by: str | None = None, result_model: str | None = None
) -> tuple[str, list[Path]]:
    """A finished run that registered ``name``: card (trained_from this run unless ``made_by``), weights and adapter."""
    run_id = finished_run(lab, name=name)
    weights, adapter = lab / "models" / name, lab / "adapters" / name
    for folder in (weights, adapter):
        folder.mkdir(parents=True)
        (folder / "w.bin").write_bytes(b"x")
    model = result_model or name
    card = models_config_dir() / f"{name}.yaml"
    if model == name:
        card.write_text(
            f"id: {name}\nname: Made {name}\nrole: serve\nengine: laya\nlocal_dir: {name}\nparams_b: 0.42\n"
            f"trained_from:\n  base_model: laya\n  run_id: {made_by or run_id}\n  dataset_id: tickets\n  method: full\n",
            encoding="utf-8",
        )
    (store.run_path(run_id, lab) / "result.json").write_text(
        json.dumps(
            {"seconds": 1.0, "model_id": model, "model_dir": str(weights), "adapter_dir": str(adapter)}
        ),
        encoding="utf-8",
    )
    return run_id, [card, weights, adapter]


def test_delete_with_model_removes_what_the_run_registered(api: TestClient, lab: Path) -> None:
    run_id, made = _made(lab)
    url = f"/api/training/runs/{run_id}"
    plain = api.delete(url, params={"preview": True}).json()
    assert plain["paths"] == [str(store.run_path(run_id, lab).resolve())]
    assert plain["model"]["id"] == "made-a" and plain["model"]["blocker"] is None
    assert plain["model"]["paths"] == [str(path.resolve()) for path in made]
    both = api.delete(url, params={"preview": True, "with_model": True}).json()
    assert both["paths"] == plain["paths"] + plain["model"]["paths"] and all(path.exists() for path in made)
    gone = api.delete(url, params={"with_model": True}).json()
    assert gone["deleted"] and gone["paths"] == both["paths"]
    assert not any(path.exists() for path in made) and not store.run_path(run_id, lab).exists()
    assert "made-a" not in [m["id"] for m in list_models(lab_root=lab)]
    assert (lab / "models" / "laya" / "model.safetensors").exists()


def test_delete_without_the_flag_keeps_the_model(api: TestClient, lab: Path) -> None:
    run_id, made = _made(lab)
    assert api.delete(f"/api/training/runs/{run_id}").json()["deleted"]
    assert all(path.exists() for path in made)


def test_delete_never_offers_a_base_or_a_model_made_elsewhere(api: TestClient, lab: Path) -> None:
    other, other_paths = _made(lab, "made-b", made_by="20261001T000000Z-99999999")
    base_run, _ = _made(lab, "made-c", result_model="laya")
    plain = finished_run(lab, name="tuned-real")  # tuned-real's card has no trained_from
    for run_id in (other, base_run, plain):
        assert (
            api.delete(f"/api/training/runs/{run_id}", params={"preview": True, "with_model": True}).json()[
                "model"
            ]
            is None
        )
        assert api.delete(f"/api/training/runs/{run_id}", params={"with_model": True}).json()["deleted"]
    assert all(path.exists() for path in other_paths)
    assert (models_config_dir() / "tuned-real.yaml").exists() and (
        lab / "models" / "laya" / "model.safetensors"
    ).exists()


@pytest.mark.parametrize("busy", ["served", "scored"])
def test_delete_with_model_refuses_while_it_is_in_use(
    api: TestClient, lab: Path, monkeypatch: pytest.MonkeyPatch, busy: str
) -> None:
    run_id, made = _made(lab)
    if busy == "served":
        monkeypatch.setattr("dgx_lab.model_server.model_server_status", lambda: {"model_id": "made-a"})
    else:
        monkeypatch.setattr(
            "dgx_lab.pipeline.pipeline_progress", lambda root=None: {"active": True, "model_id": "made-a"}
        )
    preview = api.delete(f"/api/training/runs/{run_id}", params={"preview": True}).json()
    assert f"being {busy}" in preview["model"]["blocker"]
    refused = api.delete(f"/api/training/runs/{run_id}", params={"with_model": True})
    assert refused.status_code == 409 and f"being {busy}" in refused.json()["detail"]
    assert all(path.exists() for path in made) and store.run_path(run_id, lab).exists()
