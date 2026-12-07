# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dgx_lab import dataset_builder
from dgx_lab.api.app import create_app
from dgx_lab.checks import check_dataset
from dgx_lab.corpus import load_split
from dgx_lab.dataset_builder import (
    build_dataset,
    build_from_card,
    create_dataset_card,
    inspect_source,
    render_prompt,
    update_dataset_card,
)
from dgx_lab.jobs import submit

NAMES = ["World", "Sports", "Business", "Tech"]


@pytest.fixture(autouse=True)
def _allow_tmp_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dataset_builder.IMPORT_DIRS_ENV, str(tmp_path))


def test_file_sources_outside_import_folders_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows(3))
    monkeypatch.delenv(dataset_builder.IMPORT_DIRS_ENV)
    with pytest.raises(ValueError, match="DGX_LAB_IMPORT_DIRS"):
        inspect_source(f"file:{source}", limit=3)
    escape = tmp_path / "lab" / ".." / "rows.jsonl"
    monkeypatch.setenv(dataset_builder.IMPORT_DIRS_ENV, str(tmp_path / "lab"))
    with pytest.raises(ValueError, match="DGX_LAB_IMPORT_DIRS"):
        inspect_source(f"file:{escape}", limit=3)
    monkeypatch.setenv(dataset_builder.IMPORT_DIRS_ENV, str(tmp_path))
    assert inspect_source(f"file:{source}", limit=3)["rows"]


def _rows(n: int = 100) -> list[dict[str, Any]]:
    return [{"body": f"story number {i} about {NAMES[i % 4]}", "cls": i % 4} for i in range(n)]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _card(source: Path, **build: Any) -> dict[str, Any]:
    return {
        "id": "toy",
        "name": "Toy",
        "task": "categorize",
        "license": "mit",
        "build": {
            "source": f"file:{source}",
            "seed": 1,
            "ratios": {"train": 0.8, "test": 0.1, "gold": 0.1},
            "fields": {"text": "body", "label": "cls"},
            "prompt": "One of: {labels}\n\n{text}",
            **build,
        },
    }


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path / "lab"))
    monkeypatch.setattr("dgx_lab.catalog.repo_root", lambda: tmp_path / "repo")
    return tmp_path / "lab"


def test_jsonl_build_splits_and_passes_checks(tmp_path: Path, lab: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows())
    manifest = build_from_card(_card(source, label_names=NAMES), lab)
    assert manifest["counts"] == {"train": 80, "test": 10, "gold": 10}
    report = check_dataset("toy", lab)
    assert report["ok"], report["summary"]
    assert report["card"]["sha256"]["gold"] == manifest["sha256"]["gold"]
    row = load_split("toy", "gold", lab)[0]
    assert row["reference"] in NAMES
    assert row["messages"][0]["content"].startswith("One of: World, Sports, Business, Tech")
    assert row["fields"]["text"] in row["messages"][0]["content"]
    assert row["fields"]["label"] == row["reference"]


def test_csv_build_derives_labels_from_train(tmp_path: Path, lab: Path) -> None:
    source = tmp_path / "rows.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["body", "cls"])
        writer.writeheader()
        writer.writerows({"body": r["body"], "cls": NAMES[r["cls"]].lower()} for r in _rows())
    manifest = build_from_card(_card(source), lab)
    assert manifest["counts"] == {"train": 80, "test": 10, "gold": 10}
    assert manifest["labels"] == sorted(name.lower() for name in NAMES)
    assert check_dataset("toy", lab)["ok"]


def test_sample_and_seed_are_deterministic(tmp_path: Path, lab: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows(200))
    first = build_from_card(_card(source, sample=50, label_names=NAMES), lab)
    again = build_from_card(_card(source, sample=50, label_names=NAMES), lab)
    assert first["rows"] == 50
    assert first["sha256"] == again["sha256"]


def test_prompt_rendering() -> None:
    values = {"labels": "a, b", "text": "T", "context": "C", "question": "Q"}
    assert render_prompt("{labels}|{text}|{context}|{question}|{other}", values) == "a, b|T|C|Q|{other}"


def test_extract_maps_squad_style_answers(tmp_path: Path, lab: Path) -> None:
    rows = [
        {"c": f"ctx {i}", "q": f"q {i}", "a": {"text": [f"ans {i}"], "answer_start": [0]}} for i in range(20)
    ]
    source = _jsonl(tmp_path / "qa.jsonl", rows)
    card = {
        "id": "toy-qa",
        "name": "QA",
        "task": "extract",
        "build": {
            "source": f"file:{source}",
            "ratios": {"train": 0.6, "test": 0.2, "gold": 0.2},
            "fields": {"context": "c", "question": "q", "answer": "a"},
            "prompt": "Context: {context}\nQuestion: {question}",
        },
    }
    build_from_card(card, lab)
    row = load_split("toy-qa", "train", lab)[0]
    assert row["reference"].startswith("ans ")
    assert "Question: q" in row["messages"][0]["content"]


def test_create_refuses_overwrite_and_validates(tmp_path: Path, lab: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows())
    card = _card(source)
    create_dataset_card(card)
    with pytest.raises(ValueError, match="already exists"):
        create_dataset_card(card)
    bad = _card(source)
    bad["id"] = "Bad Id"
    with pytest.raises(ValueError):
        create_dataset_card(bad)
    bad = _card(source, ratios={"train": 0.5, "test": 0.1, "gold": 0.1})
    bad["id"] = "other"
    with pytest.raises(ValueError, match="sum to 1"):
        create_dataset_card(bad)
    bad = _card(source)
    bad["id"], bad["task"] = "other", "nonsense"
    with pytest.raises(ValueError, match="task"):
        create_dataset_card(bad)
    update_dataset_card("toy", {**card, "name": "Renamed"})
    assert dataset_builder.load_card("toy")["name"] == "Renamed"
    with pytest.raises(FileNotFoundError):
        update_dataset_card("missing", {**card, "id": "missing"})


def test_contamination_check_catches_duplicate(tmp_path: Path, lab: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows())
    build_from_card(_card(source, label_names=NAMES), lab)
    assert check_dataset("toy", lab)["ok"]
    gold = load_split("toy", "gold", lab)
    train = load_split("toy", "train", lab)
    gold[0]["messages"][0]["content"] = "  " + train[0]["messages"][0]["content"].upper()
    path = lab / "datasets" / "toy" / "gold.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in gold), encoding="utf-8")
    report = check_dataset("toy", lab)
    assert not report["ok"]
    failed = [check["name"] for check in report["checks"] if not check["ok"]]
    assert failed == ["contamination_train_gold"]


def test_skew_and_length_only_warn(tmp_path: Path, lab: Path) -> None:
    rows = [
        {"body": f"text {i}" + "x" * (17000 if i == 0 else 0), "cls": 1 if i % 10 == 0 else 0}
        for i in range(100)
    ]
    source = _jsonl(tmp_path / "rows.jsonl", rows)
    build_from_card(_card(source, label_names=NAMES), lab)
    report = check_dataset("toy", lab)
    assert report["ok"]
    warned = {check["name"] for check in report["checks"] if check.get("severity") == "warn"}
    assert "label_skew" in warned


def test_inspect_file_sources(tmp_path: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows(10))
    out = inspect_source(f"file:{source}", limit=3)
    assert out["columns"] == ["body", "cls"]
    assert len(out["rows"]) == 3
    with pytest.raises(ValueError):
        inspect_source("ftp:nope")


def test_inspect_hf_uses_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        dataset_builder, "_hf_json", lambda url, params: {"splits": [{"config": "default", "split": "train"}]}
    )
    monkeypatch.setattr(
        dataset_builder.corpus, "fetch_rows", lambda spec, split, offset, length: [{"text": "x", "label": 1}]
    )
    out = inspect_source("hf:org/name")
    assert out["columns"] == ["text", "label"]
    assert out["splits"] == [{"config": "default", "split": "train"}]


def test_builtin_card_rebuild_dispatch(lab: Path, tmp_path: Path) -> None:
    configs = tmp_path / "repo" / "configs" / "datasets"
    configs.mkdir(parents=True)
    (configs / "snake.yaml").write_text(
        "id: snake\nname: Snake\ntask: decide\nsource: generate:snake\n", encoding="utf-8"
    )
    result = build_dataset("snake", lab)
    assert result["counts"]["gold"] > 0
    assert result["ok"], result["summary"]


def test_api_flow(tmp_path: Path, lab: Path) -> None:
    client = TestClient(create_app(serve_frontend=False))
    source = _jsonl(tmp_path / "rows.jsonl", _rows())
    seen = client.post("/api/datasets/inspect", json={"source": f"file:{source}"})
    assert seen.status_code == 200 and seen.json()["columns"] == ["body", "cls"]
    assert client.post("/api/datasets/inspect", json={"source": "bogus"}).status_code == 400
    card = _card(source, label_names=NAMES)
    assert client.post("/api/datasets", json=card).status_code == 200
    assert client.post("/api/datasets", json=card).status_code == 400
    assert client.put("/api/datasets/toy", json={**card, "name": "Toy 2"}).status_code == 200
    assert client.post("/api/datasets/nope/build").status_code == 404
    started = client.post("/api/datasets/toy/build")
    assert started.status_code == 200
    job_id = started.json()["id"]
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.05)
    assert job["status"] == "succeeded", job["error"]
    assert job["result"]["counts"] == {"train": 80, "test": 10, "gold": 10}
    checks = client.get("/api/datasets/toy/checks").json()
    assert checks["ok"] and checks["card"]["build"]["fields"]["text"] == "body"
    listed = {item["id"]: item for item in client.get("/api/datasets").json()["datasets"]}
    assert listed["toy"]["splits"]["gold"] == 10


def test_job_wait_builds_with_progress(tmp_path: Path, lab: Path) -> None:
    source = _jsonl(tmp_path / "rows.jsonl", _rows())
    create_dataset_card(_card(source, label_names=NAMES))
    state = submit("dataset-build", "dataset:toy", lambda job: build_dataset("toy", job=job), wait=True)
    assert state["status"] == "succeeded"
    assert state["progress"]["done"] == state["progress"]["total"]


def test_split_sizes_fill_every_split() -> None:
    from dgx_lab.dataset_builder import _split_sizes

    small = _split_sizes(5, {"train": 0.35, "test": 0.55, "gold": 0.1})
    assert sum(small.values()) == 5 and min(small.values()) >= 1
    assert sum(_split_sizes(1001, {"train": 0.8, "test": 0.1, "gold": 0.1}).values()) == 1001
    with pytest.raises(ValueError, match="at least 3"):
        _split_sizes(2, {"train": 0.8, "test": 0.1, "gold": 0.1})


def test_dedupe_and_labels_from_all_rows() -> None:
    from dgx_lab.dataset_builder import _dedupe

    rows = [
        {"text": "Hello  World", "label": "a"},
        {"text": "hello world", "label": "a"},
        {"text": "other", "label": "z"},
    ]
    assert [row["text"] for row in _dedupe(rows, "{labels}: {text}", "a, z")] == ["Hello  World", "other"]


def test_cached_check_reuses_report_until_a_split_changes(tmp_path, monkeypatch) -> None:
    import os
    import time

    from dgx_lab import checks

    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    dest = tmp_path / "datasets" / "tiny"
    dest.mkdir(parents=True)
    row = {"id": "r", "task": "categorize", "reference": "a", "messages": [{"role": "user", "content": "x"}]}
    for split in ("train", "test", "gold"):
        (dest / f"{split}.jsonl").write_text(json.dumps({**row, "id": split}) + "\n", encoding="utf-8")
    calls = []
    real = checks.check_dataset
    monkeypatch.setattr(checks, "check_dataset", lambda *a, **k: calls.append(1) or real(*a, **k))
    checks.cached_check("tiny", tmp_path)
    checks.cached_check("tiny", tmp_path)
    assert len(calls) == 1
    later = time.time() + 5
    os.utime(dest / "gold.jsonl", (later, later))
    checks.cached_check("tiny", tmp_path)
    assert len(calls) == 2


def test_preview_rows_carry_template_fields(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from dgx_lab.api.app import create_app

    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    dest = tmp_path / "datasets" / "fielded"
    dest.mkdir(parents=True)
    row = {
        "id": "g0",
        "task": "categorize",
        "reference": "a",
        "fields": {"text": "hello", "labels": "a, b"},
        "messages": [{"role": "user", "content": "Reply: a, b\n\nhello"}],
    }
    (dest / "gold.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    body = (
        TestClient(create_app(serve_frontend=False))
        .get("/api/datasets/fielded/preview", params={"split": "gold"})
        .json()
    )
    assert body["rows"][0]["fields"] == {"text": "hello", "labels": "a, b"}
