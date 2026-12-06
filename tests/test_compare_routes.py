# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Compare, matrix, requirements and export routes."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from compare_helpers import make_run
from fastapi.testclient import TestClient

from dgx_lab.api.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    req_dir = tmp_path / "requirements"
    monkeypatch.setattr("dgx_lab.requirements.requirements_dir", lambda config_root=None: req_dir)
    return TestClient(create_app(serve_frontend=False))


def _cases(n: int, good: int) -> list[dict]:
    return [{"id": f"c{i}", "ok": i < good, "exact": i < good, "f1": 0.0} for i in range(n)]


def test_matrix_and_exports(client: TestClient, tmp_path: Path) -> None:
    run_id = make_run(
        tmp_path, "m1", "support-category", 0.8, cases=_cases(10, 8), profile={"p95_latency_ms": 12.0}
    )
    body = client.get("/api/matrix?split=gold&row_limit=all").json()
    assert body["cells"]["m1"]["support-category"]["run_id"] == run_id
    assert client.get("/api/matrix?split=nope").status_code == 400
    assert client.get("/api/matrix?row_limit=zero").status_code == 400

    csv_text = client.get("/api/matrix/export?format=csv").text.splitlines()
    assert csv_text[0].startswith("model_id,dataset_id,split,run_id")
    assert csv_text[1].startswith("m1,support-category,gold," + run_id)
    assert client.get("/api/matrix/export?format=json").json()["split"] == "gold"
    assert client.get("/api/matrix/export?format=xml").status_code == 400

    resp = client.get(f"/api/runs/{run_id}/export/mlflow")
    assert resp.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(resp.content)).namelist()
    assert {"meta.yaml", "params/model_id", "metrics/primary_value", "artifacts/cases.json"} <= set(names)
    line = zipfile.ZipFile(io.BytesIO(resp.content)).read("metrics/primary_value").decode().split()
    assert len(line) == 3 and line[1] == "0.8" and line[2] == "0"
    assert client.get("/api/runs/20200101T000000Z-deadbeef/export/mlflow").status_code == 404


def test_compare_has_significance(client: TestClient, tmp_path: Path) -> None:
    a = make_run(tmp_path, "m1", "support-category", 0.9, cases=_cases(50, 45))
    b = make_run(tmp_path, "m2", "support-category", 0.5, cases=_cases(50, 25))
    for resp in (
        client.get(f"/api/runs/{a}/compare/{b}"),
        client.post("/api/compare", json={"left": a, "right": b}),
    ):
        data = resp.json()
        assert data["left"] == a and "paired" in data
        assert data["significance"]["ci_low"] > 0
    other = make_run(tmp_path, "m3", "support-intent", 0.5, cases=_cases(5, 1))
    assert client.get(f"/api/runs/{a}/compare/{other}").json()["significance"] is None


def test_requirements_crud_and_evaluate(client: TestClient, tmp_path: Path) -> None:
    make_run(tmp_path, "m1", "support-category", 0.9, cases=_cases(40, 36))
    make_run(tmp_path, "m2", "support-category", 0.7, cases=_cases(40, 28))
    profile = {
        "id": "triage",
        "constraints": [{"dataset": "support-category", "metric": "exact_match", "op": ">=", "value": 0.8}],
    }
    assert client.post("/api/requirements", json=profile).status_code == 200
    assert client.post("/api/requirements", json=profile).status_code == 400
    assert client.post("/api/requirements", json={"id": "x", "constraints": []}).status_code == 400
    assert [p["id"] for p in client.get("/api/requirements").json()["profiles"]] == ["triage"]
    assert client.get("/api/requirements/triage").json()["split"] == "gold"
    assert client.get("/api/requirements/nope").status_code == 404

    ranked = client.post("/api/requirements/triage/evaluate").json()["ranked"]
    assert ranked[0]["model_id"] == "m1" and ranked[0]["meets_all"]
    m2 = next(row for row in ranked if row["model_id"] == "m2")
    assert not m2["meets_all"] and m2["failures"]
    assert client.post("/api/requirements/evaluate", json=profile).json()["ranked"][0]["model_id"] == "m1"
    assert client.post("/api/requirements/evaluate?split=bad", json=profile).status_code == 400

    updated = {**profile, "constraints": [{**profile["constraints"][0], "value": 0.6}]}
    assert client.put("/api/requirements/triage", json=updated).json()["constraints"][0]["value"] == 0.6
    assert client.put("/api/requirements/ghost", json=updated).status_code == 404
    assert client.delete("/api/requirements/triage").json()["deleted"] is True
    assert client.delete("/api/requirements/triage").status_code == 404
