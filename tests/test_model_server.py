# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model server swap/stop/download with docker, HTTP and Hugging Face mocked."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import pytest
from fastapi.testclient import TestClient

from dgx_lab import catalog, jobs, model_server, pipeline
from dgx_lab.api.app import create_app
from dgx_lab.audit import read_audit
from dgx_lab.catalog import CatalogLockedError, catalog_serve, list_models
from dgx_lab.tracking import create_run, write_lock_record

REPO = Path(__file__).resolve().parents[1]
IMAGE = "vllm/vllm-openai@sha256:" + "a" * 64
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lab"
    configs = tmp_path / "repo"
    shutil.copytree(REPO / "configs" / "models", configs / "configs" / "models")
    monkeypatch.setattr(catalog, "repo_root", lambda: configs)
    monkeypatch.setenv("DGX_LAB_ROOT", str(root))
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
    monkeypatch.setenv("VLLM_IMAGE", IMAGE)
    monkeypatch.delenv("DGX_LAB_MODEL_PORT", raising=False)
    monkeypatch.setattr(model_server, "pipeline_progress", lambda: {"active": False})
    for model_id in ("qwen3-8b", "deepseek-r1-qwen-7b"):
        weights = root / "models" / model_id
        weights.mkdir(parents=True)
        (weights / "model.safetensors").write_bytes(b"w")
    return root


class FakeDocker:
    """Stands in for subprocess.run (docker compose) and the loopback /v1/models probe."""

    def __init__(self, ready_after: int = 2) -> None:
        self.events: list[str] = []
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.served: str | None = None
        self.pending: str | None = None
        self.ready_after = ready_after
        self.polls = 0

    def run(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert isinstance(cmd, list) and "shell" not in kwargs
        env = kwargs["env"]
        self.calls.append((cmd, env))
        if "down" in cmd:
            self.events.append("down")
            self.served = None
        elif "up" in cmd:
            self.events.append("up")
            self.pending = env["SERVED_MODEL_NAME"]
            self.polls = 0
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def served_ids(self, base_url: str, token: str) -> set[str]:
        assert base_url.startswith("http://127.0.0.1")
        self.events.append("poll")
        self.polls += 1
        if self.pending and self.polls >= self.ready_after:
            self.served, self.pending = self.pending, None
        return {self.served} if self.served else set()

    def smoke(self, **kwargs: Any) -> dict[str, Any]:
        self.events.append("smoke")
        assert kwargs["bind_host"] == "127.0.0.1"
        return {"ok": True, "status_code": 200, "model": kwargs["model"]}


@pytest.fixture()
def docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(model_server.subprocess, "run", fake.run)
    monkeypatch.setattr(model_server, "_served_ids", fake.served_ids)
    monkeypatch.setattr(pipeline, "_served_ids", lambda *_a: {fake.served} if fake.served else set())
    monkeypatch.setattr(model_server, "smoke_chat", fake.smoke)
    monkeypatch.setattr(model_server, "_git_commit", lambda: "f" * 40)
    monkeypatch.setattr(model_server, "POLL_INTERVAL_S", 0.0)
    return fake


def _finish(job: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    state = jobs.get_job(job["id"])
    while state["status"] in jobs.ACTIVE and time.monotonic() < deadline:
        time.sleep(0.02)
        state = jobs.get_job(job["id"])
    return state


def test_catalog_serve_uses_generic_compose_and_serve_block(lab: Path) -> None:
    card = lab.parent / "repo" / "configs" / "models" / "deepseek-r1-qwen-7b.yaml"
    text = card.read_text(encoding="utf-8").replace("max_model_len: 8192", "max_model_len: 16384")
    card.write_text(text.replace("extra_args: []", "extra_args: [--enable-prefix-caching]"), encoding="utf-8")
    spec = catalog_serve("deepseek-r1-qwen-7b", lab_root=lab)
    assert spec["compose"] == "deployments/vllm.compose.yaml"
    assert spec["env"]["MAX_MODEL_LEN"] == "16384"
    assert spec["env"]["GPU_MEMORY_UTILIZATION"] == "0.75"
    assert spec["env"]["VLLM_EXTRA_ARGS"] == "--enable-prefix-caching"
    assert spec["env"]["SERVED_MODEL_NAME"] == "deepseek-r1-qwen-7b"
    card.write_text(text.replace("extra_args: []", "extra_args: [--host=0.0.0.0]"), encoding="utf-8")
    with pytest.raises(ValueError, match="may not set --host"):
        catalog_serve("deepseek-r1-qwen-7b", lab_root=lab)
    card.write_text(text.replace("extra_args: []", "extra_args: ['--x; rm -rf /']"), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe"):
        catalog_serve("deepseek-r1-qwen-7b", lab_root=lab)


def test_swap_order_stop_up_wait_smoke(lab: Path, docker: FakeDocker) -> None:
    result = model_server.swap_model("qwen3-8b", sleep=lambda _s: None)
    assert docker.events[0:2] == ["down", "up"]
    assert docker.events[-1] == "smoke"
    assert set(docker.events[2:-1]) == {"poll"}
    down_cmd, _ = docker.calls[0]
    up_cmd, up_env = docker.calls[1]
    assert down_cmd[:5] == ["docker", "compose", "-p", "deployments", "-f"]
    assert up_cmd[-2:] == ["up", "-d"] and up_cmd[5].endswith("deployments/vllm.compose.yaml")
    assert up_env["MODEL_DIR"] == str(lab / "models" / "qwen3-8b")
    assert up_env["MAX_MODEL_LEN"] == "8192" and up_env["VLLM_IMAGE"] == IMAGE
    assert up_env["SERVE_PORT"] == "8000"
    assert result["load_s"] is not None and result["smoke_ok"] is True
    record = json.loads((lab / "serving.json").read_text(encoding="utf-8"))
    assert record["model_id"] == "qwen3-8b"
    assert record["image_digest"] == "sha256:" + "a" * 64
    assert record["load_s"] == result["load_s"]


def test_swap_times_out(lab: Path, docker: FakeDocker) -> None:
    docker.ready_after = 10**9
    with pytest.raises(TimeoutError):
        model_server.swap_model("qwen3-8b", timeout_s=0.0, sleep=lambda _s: None)
    assert "smoke" not in docker.events


def test_serve_job_records_load_and_status(lab: Path, docker: FakeDocker) -> None:
    job = model_server.start_model_server("qwen3-8b")
    assert job["kind"] == "serve" and job["resource"] == "serve"
    state = _finish(job)
    assert state["status"] == "succeeded", state
    assert state["result"]["load_s"] is not None
    status = model_server.model_server_status()
    assert status["model_id"] == "qwen3-8b"
    assert status["status"] == "ready" and status["serving"] is True
    assert status["load_s"] == state["result"]["load_s"]
    assert status["job"]["id"] == job["id"]
    assert model_server.serving_busy() is None
    actions = [entry["action"] for entry in read_audit(lab)]
    assert "serve" in actions


def test_stop_job(lab: Path, docker: FakeDocker) -> None:
    model_server.swap_model("qwen3-8b", sleep=lambda _s: None)
    state = _finish(model_server.stop_model_server())
    assert state["kind"] == "serve-stop" and state["status"] == "succeeded"
    assert docker.events[-1] == "down"
    assert model_server.read_serving()["model_id"] is None
    assert model_server.model_server_status()["status"] == "idle"
    assert read_audit(lab)[0]["action"] == "serve.stop"


def test_refuses_while_pipeline_active(
    lab: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_server, "pipeline_progress", lambda: {"active": True, "model_id": "qwen3-8b"})
    with pytest.raises(ValueError, match="score is running"):
        model_server.start_model_server("deepseek-r1-qwen-7b")
    with pytest.raises(ValueError, match="score is running"):
        model_server.stop_model_server()
    assert docker.calls == []
    client = TestClient(create_app(serve_frontend=False))
    assert client.post("/api/models/qwen3-8b/serve").status_code == 400
    assert client.post("/api/serve/stop").status_code == 400


def test_serving_busy_while_job_active(
    lab: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = jobs.threading.Event()
    monkeypatch.setattr(model_server, "swap_model", lambda *_a, **_k: release.wait(5))
    job = model_server.start_model_server("qwen3-8b")
    try:
        assert "switching to qwen3-8b" in (model_server.serving_busy() or "")
        assert model_server.start_model_server("qwen3-8b")["id"] == job["id"]
        with pytest.raises(jobs.JobBusy):
            model_server.start_model_server("deepseek-r1-qwen-7b")
        assert model_server.model_server_status()["status"] == "starting"
    finally:
        release.set()
        _finish(job)


def _fake_hub(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    class FakeApi:
        def model_info(self, repo: str, revision: str | None = None, token: Any = None) -> Any:
            calls.append({"info": repo, "revision": revision, "token": token})
            return SimpleNamespace(sha=SHA)

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        local = Path(kwargs["local_dir"])
        (local / "config.json").write_text("{}", encoding="utf-8")
        (local / "model.safetensors").write_bytes(b"0123456789")
        return str(local)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)


def test_download_records_revision(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    _fake_hub(monkeypatch, calls)
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    shutil.rmtree(lab / "models" / "deepseek-r1-qwen-7b")
    state = _finish(model_server.start_download("deepseek-r1-qwen-7b"))
    assert state["status"] == "succeeded", state
    assert state["kind"] == "model-download" and state["resource"] == "model:deepseek-r1-qwen-7b"
    assert calls[0]["token"] == "hf-secret"
    assert calls[1]["revision"] == SHA and calls[1]["repo_id"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    record = json.loads((lab / "models" / "deepseek-r1-qwen-7b" / ".dgx-lab-download.json").read_text())
    assert record["revision"] == SHA
    assert record["files"] == ["config.json", "model.safetensors"]
    assert record["bytes"] == 12 and record["finished_at"]
    models = {m["id"]: m for m in list_models(lab_root=lab)}
    assert models["deepseek-r1-qwen-7b"]["revision"] == SHA
    assert models["deepseek-r1-qwen-7b"]["installed"] is True
    entry = read_audit(lab)[0]
    assert entry["action"] == "model.download" and entry["details"]["revision"] == SHA
    assert "hf-secret" not in (lab / "audit.jsonl").read_text()
    assert model_server.lab_provenance("deepseek-r1-qwen-7b")["model_revision"] == SHA


def test_download_refuses_locked_model(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_hub(monkeypatch, [])
    write_lock_record({"model_id": "qwen3-8b", "locked": True}, root=lab)
    with pytest.raises(CatalogLockedError):
        model_server.download_model("qwen3-8b")


def test_lab_provenance(lab: Path, docker: FakeDocker) -> None:
    model_server.swap_model("qwen3-8b", sleep=lambda _s: None)
    prov = model_server.lab_provenance("qwen3-8b")
    assert prov == {"model_revision": None, "vllm_image": IMAGE, "git_commit": "f" * 40}
    assert model_server.lab_provenance("laya")["vllm_image"] is None


def test_routes(lab: Path, docker: FakeDocker) -> None:
    client = TestClient(create_app(serve_frontend=False))
    assert client.get("/api/serve").json()["status"] == "idle"
    res = client.post("/api/models/qwen3-8b/serve")
    assert res.status_code == 200 and res.json()["kind"] == "serve"
    assert _finish(res.json())["status"] == "succeeded"
    status = client.get("/api/serve").json()
    assert status["model_id"] == "qwen3-8b" and status["status"] == "ready"
    alias = client.get("/api/model-server").json()
    assert alias["model_id"] == "qwen3-8b" and alias["serving"] is True
    start = client.post("/api/model-server/start", json={"model_id": "deepseek-r1-qwen-7b"})
    assert start.status_code == 200 and start.json()["status"] == "starting"
    assert _finish(start.json()["job"])["status"] == "succeeded"
    assert client.get("/api/serve").json()["model_id"] == "deepseek-r1-qwen-7b"
    stop = client.post("/api/serve/stop")
    assert stop.status_code == 200 and stop.json()["kind"] == "serve-stop"
    _finish(stop.json())
    assert client.get("/api/serve").json()["status"] == "idle"
    assert client.post("/api/models/laya/serve").status_code == 400
    assert client.post("/api/models/nope/serve").status_code == 404
    assert client.post("/api/models/nope/download").status_code == 404


def test_repro_endpoint(lab: Path) -> None:
    config = lab.parent / "run.yaml"
    config.write_text("name: x\n", encoding="utf-8")
    run_id, _ = create_run(
        config,
        root=lab,
        extra_meta={
            "via": "pipeline",
            "model_id": "qwen3-8b",
            "dataset_id": "ag-news",
            "split": "gold",
            "runner": "endpoint",
            "library_id": "categorize-v1",
            "row_limit": 50,
            "dataset_sha256": "d" * 64,
            "prompt_id": "categorize-terse",
            "prompt_sha": "p" * 64,
            "generation": {"temperature": 0, "max_tokens": 1024, "system_prompt": "Be terse, it's fine."},
        },
    )
    client = TestClient(create_app(serve_frontend=False))
    body = client.get(f"/api/runs/{run_id}/repro").json()
    assert body["kind"] == "pipeline"
    assert body["cli"].startswith("uv run dgxlab score --model qwen3-8b --dataset ag-news --split gold")
    assert "--runner endpoint --library categorize-v1 --limit 50" in body["cli"]
    assert "--temperature 0 --max-tokens 1024" in body["cli"]
    assert "--prompt-id categorize-terse" in body["cli"]
    assert "'Be terse, it'\"'\"'s fine.'" in body["cli"]
    assert body["args"]["generation"] == {"temperature": 0, "max_tokens": 1024}
    assert body["args"]["system_prompt"] == "Be terse, it's fine."
    assert "/api/pipeline/run" in body["curl"]
    assert body["shas"]["dataset_sha256"] == "d" * 64
    assert body["shas"]["prompt_sha"] == "p" * 64
    assert body["shas"]["model_revision"] is None
    assert client.get("/api/runs/missing-run/repro").status_code == 404


def test_cli_score_parses_repro_args(monkeypatch: pytest.MonkeyPatch) -> None:
    from dgx_lab import cli, pipeline

    seen: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> dict[str, Any]:
        seen.update(kwargs)
        return {"run_id": "r", "status": "passed"}

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run)
    code = cli.main(
        [
            "score",
            "--model",
            "qwen3-8b",
            "--dataset",
            "ag-news",
            "--runner",
            "endpoint",
            "--limit",
            "5",
            "--temperature",
            "0",
            "--max-tokens",
            "64",
            "--system-prompt",
            "hi",
        ]
    )
    assert code == 0
    assert seen["model_id"] == "qwen3-8b" and seen["limit"] == 5
    assert seen["generation"] == {"temperature": 0.0, "max_tokens": 64}
    assert seen["system_prompt"] == "hi"


def test_sweep_swap_is_visible_and_blocks_manual_serve(
    lab: Path, docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    seen: dict[str, Any] = {}
    gate = threading.Event()
    real_smoke = docker.smoke

    def slow_smoke(**kwargs: Any) -> dict[str, Any]:
        seen["busy"] = model_server.serving_busy()
        try:
            model_server.start_model_server("deepseek-r1-qwen-7b")
        except ValueError as exc:
            seen["manual"] = str(exc)
        gate.set()
        return real_smoke(**kwargs)

    monkeypatch.setattr(model_server, "smoke_chat", slow_smoke)
    sweep = jobs.submit(
        "sweep", "pipeline", lambda job: model_server.swap_model("qwen3-8b", sleep=lambda _s: None)
    )
    assert gate.wait(5)
    for _ in range(100):
        if jobs.get_job(sweep["id"])["status"] != "running":
            break
        time.sleep(0.02)
    assert "switching to qwen3-8b" in seen["busy"]
    assert "switching to qwen3-8b" in seen["manual"] or "sweep is running" in seen["manual"]
    assert model_server.serving_busy() is None
    with pytest.raises(ValueError, match="sweep is running"):
        gate2 = threading.Event()
        blocker = jobs.submit("sweep", "pipeline", lambda job: gate2.wait(5))
        try:
            model_server.stop_model_server()
        finally:
            gate2.set()
            for _ in range(100):
                if jobs.get_job(blocker["id"])["status"] != "running":
                    break
                time.sleep(0.02)


def test_repro_carries_judge_and_decision_adapter() -> None:
    from dgx_lab.api.routes_runs import repro_commands

    meta = {
        "via": "pipeline",
        "model_id": "qwen3-8b",
        "dataset_id": "samsum",
        "split": "gold",
        "runner": "endpoint",
        "library_id": "judge",
        "judge_model": "deepseek-r1-qwen-7b",
        "decision_adapter_mode": "none",
    }
    out = repro_commands(meta)
    assert out["args"]["judge_model"] == "deepseek-r1-qwen-7b"
    assert out["args"]["decision_adapter"] == "none"
    assert "--judge-model deepseek-r1-qwen-7b" in out["cli"] and "--decision-adapter none" in out["cli"]


def test_stale_serving_record_reads_idle(lab: Path, docker: FakeDocker) -> None:
    from dgx_lab.tracking import write_json

    write_json(lab / "serving.json", {"model_id": "qwen3-8b", "load_s": 200.0})
    status = model_server.model_server_status()
    assert status["status"] == "idle"
    assert status["model_id"] is None and status["serving"] is False
    assert status["serving_record"]["model_id"] == "qwen3-8b"


def test_repro_and_cli_carry_thinking_and_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    from dgx_lab import cli, pipeline
    from dgx_lab.api.routes_runs import repro_commands

    meta = {
        "via": "pipeline",
        "model_id": "qwen3-8b",
        "dataset_id": "bitext-category",
        "split": "gold",
        "runner": "endpoint",
        "library_id": "label-exact",
        "generation": {
            "temperature": 0,
            "max_tokens": 128,
            "thinking": False,
            "concurrency": 8,
            "system_prompt": "",
        },
    }
    out = repro_commands(meta)
    assert "--thinking off" in out["cli"] and "--concurrency 8" in out["cli"]
    assert out["args"]["generation"]["thinking"] is False and out["args"]["generation"]["concurrency"] == 8

    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda **kw: seen.update(kw) or {"run_id": "r", "status": "passed"}
    )
    assert (
        cli.main(
            ["score", "--model", "qwen3-8b", "--dataset", "d", "--thinking", "off", "--concurrency", "8"]
        )
        == 0
    )
    assert seen["generation"] == {"concurrency": 8, "thinking": False}
