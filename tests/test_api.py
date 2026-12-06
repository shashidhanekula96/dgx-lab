# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""API and promotion/registry unit tests (no model download)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dgx_lab.api.app import create_app
from dgx_lab.api.routes_pipeline import PipelineBody
from dgx_lab.corpus import CorpusSpec, SplitSlice, build_corpus
from dgx_lab.experiments import list_experiments


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path / "dgx-lab"))
    app = create_app(serve_frontend=False)
    return TestClient(app)


def _score(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """POST /pipeline/run returns a job. Wait for it and return the run result."""
    started = client.post("/api/pipeline/run", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.05)
    assert job["status"] == "succeeded", job
    return job["result"]


def test_health(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_pipeline_rejects_invalid_generation_settings() -> None:
    with pytest.raises(ValueError, match="less than or equal to 2"):
        PipelineBody.model_validate(
            {
                "model_id": "qwen3-8b",
                "dataset_id": "ag-news",
                "runner": "endpoint",
                "generation": {"temperature": 2.5},
            }
        )


def test_experiments_listed(client: TestClient) -> None:
    res = client.get("/api/experiments")
    assert res.status_code == 200
    ids = {e["id"] for e in res.json()["experiments"]}
    assert "baseline-qwen3-8b" in ids
    assert "tasks-laya" in ids
    assert "tasks-qwen3-8b" in ids
    assert "tasks-jev-9b" in ids


def test_create_run_and_promotion(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path / "dgx-lab"))
    res = client.post("/api/runs", json={"experiment_id": "baseline-qwen3-8b", "note": "test"})
    assert res.status_code == 200
    run_id = res.json()["run_id"]
    detail = client.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["meta"]["run_id"] == run_id
    assert "promotion" in body
    assert body["promotion"]["promotable"] is False


def test_catalog_routes(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = tmp_path / "dgx-lab"
    weights = lab / "models" / "qwen3-8b"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"abcd")
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    models = client.get("/api/models")
    assert models.status_code == 200
    assert any(m["id"] == "qwen3-8b" and m["status"] == "installed" for m in models.json()["models"])
    datasets = client.get("/api/datasets")
    assert datasets.status_code == 200
    ids = {d["id"] for d in datasets.json()["datasets"]}
    assert "dbpedia-14" in ids
    assert "rlcd-choice-large" in ids
    assert "rlcd-noul-large" in ids
    assert "rlcd-sentiment-large" in ids
    phases = client.get("/api/phases")
    assert phases.status_code == 200
    states = {p["id"]: p["state"] for p in phases.json()["phases"]}
    assert set(states) == {1, 2}
    assert states[2] == "blocked"


def test_architecture(client: TestClient) -> None:
    res = client.get("/api/architecture")
    assert res.status_code == 200
    names = [x["name"] for x in res.json()["layers"]]
    assert names[0] == "frontend"
    assert "LoRA training run" in res.json()["deferred"]


def _ag_news(root: Path) -> None:
    spec = CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(SplitSlice("train", "train", 0, 2), SplitSlice("gold", "test", 0, 2)),
    )

    def fetch(spec: CorpusSpec, hf_split: str, offset: int, length: int) -> list[dict]:
        del spec, offset, length
        if hf_split == "train":
            return [{"text": "markets rally", "label": 2}, {"text": "stocks fall", "label": 2}]
        return [{"text": "team wins", "label": 1}, {"text": "election", "label": 0}]

    build_corpus(spec, root=root, fetch=fetch)


def test_library_dataset_and_run_report(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "dgx-lab"
    config = tmp_path / "dataset-configs"
    config.mkdir()
    (config / "ag-news.yaml").write_text(
        "id: ag-news\nname: AG News\ntask: categorize\nlocal_dir: ag-news\nlicense: unspecified-public\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)
    missing = client.get("/api/datasets/lab-smoke/preview", params={"split": "gold"})
    assert missing.status_code == 200
    assert missing.json()["rows"] == []
    _ag_news(root)
    libraries = client.get("/api/libraries")
    assert libraries.status_code == 200
    assert {item["id"] for item in libraries.json()["libraries"]} == {
        "label-exact",
        "span",
        "judge",
        "token-overlap",
        "probability",
        "episode",
        "constraint",
        "tool-call",
        "rag",
        "gen-rubric",
        "expert-mcq",
        "expert-judge",
    }
    kpis = client.get("/api/kpis")
    assert kpis.status_code == 200
    assert str(kpis.json()["path"]).endswith("tasks.yaml")
    preview = client.get("/api/datasets/ag-news/preview", params={"split": "gold", "limit": 1})
    assert preview.status_code == 200
    assert preview.json()["rows"][0]["prompt"]
    assert preview.json()["rows"][0]["reference"]
    download = client.get("/api/datasets/ag-news/download", params={"split": "gold"})
    assert download.status_code == 200
    assert "ag-news-gold-0" in download.text
    checks = client.get("/api/datasets/ag-news/checks")
    assert checks.status_code == 200
    assert checks.json()["ok"] is True
    rejected = client.post(
        "/api/pipeline/run",
        json={
            "model_id": "qwen3-8b",
            "dataset_id": "ag-news",
            "split": "gold",
            "runner": "oracle",
            "library_id": "token-overlap",
        },
    )
    assert rejected.status_code == 400
    body = _score(
        client, {"model_id": "qwen3-8b", "dataset_id": "ag-news", "split": "gold", "runner": "oracle"}
    )
    assert body["metrics"]["accuracy"] == 1.0
    report = client.get(f"/api/runs/{body['run_id']}/report")
    assert report.status_code == 200
    assert report.json()["oracle"]["gap"] == 0.0
    assert report.json()["scoring"]["rule"]
    assert report.json()["metrics"]["kpi"]["gates"][0]["how"]
    assert report.json()["profile"]["n"] == 2
    assert report.json()["insights"]["telemetry"]["p50"] is not None
    assert "gates" in report.json()["insights"]["kpi"]
    profile = client.get(f"/api/runs/{body['run_id']}/profile")
    assert profile.status_code == 200
    assert profile.json()["profile"]["runner"] == "oracle"
    cases = client.get(f"/api/runs/{body['run_id']}/cases")
    assert cases.status_code == 200
    assert cases.json()["cases"][0]["prompt"]
    exported = client.get(f"/api/runs/{body['run_id']}/export", params={"kind": "metrics"})
    assert exported.status_code == 200
    assert "accuracy" in exported.text
    board = client.get(
        "/api/leaderboard",
        params={"dataset_id": "ag-news", "split": "gold", "library_id": "label-exact", "row_limit": "all"},
    )
    assert board.status_code == 200
    assert board.json()["boards"][0]["runs"][0]["run_id"] == body["run_id"]
    capped = _score(
        client,
        {"model_id": "qwen3-8b", "dataset_id": "ag-news", "split": "gold", "runner": "baseline", "limit": 1},
    )
    assert capped["metrics"]["n"] == 1
    assert capped["metrics"]["row_limit"] == 1
    other_library = client.get(
        "/api/leaderboard", params={"dataset_id": "ag-news", "split": "gold", "library_id": "span"}
    )
    assert other_library.status_code == 200
    assert other_library.json()["boards"] == []
    progress = client.get("/api/pipeline/progress")
    assert progress.status_code == 200
    assert progress.json()["active"] is False
    assert progress.json()["phase"] == "idle"
    readiness = client.get("/api/pipeline/readiness")
    assert readiness.status_code == 200
    assert any(item["model_id"] == "qwen3-8b" for item in readiness.json()["models"])
    compared = client.get(f"/api/runs/{body['run_id']}/compare/{capped['run_id']}")
    assert compared.status_code == 200
    assert compared.json()["comparable"] is False
    assert "row limit" in compared.json()["compare_reason"]
    planned = client.delete(f"/api/runs/{body['run_id']}", params={"preview": True})
    assert planned.status_code == 200
    assert planned.json()["preview"] is True
    removed = client.delete(f"/api/runs/{body['run_id']}")
    assert removed.status_code == 200
    assert removed.json()["deleted"] is True
    gone = client.get(f"/api/runs/{body['run_id']}/report")
    assert gone.status_code == 404


def test_list_experiments_helper() -> None:
    items = list_experiments()
    assert any(i["id"] == "baseline-qwen3-8b" for i in items)
