# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Ollama / OpenAI-compatible endpoints: resolver, URL policy, keys never stored, pull, and a scored run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import make_dataset

from dgx_lab import endpoints
from dgx_lab.api.app import create_app
from dgx_lab.endpoints import NO_KEY, adapt_payload, assert_callable, check_url, ollama_base_url, resolve
from dgx_lab.model_cards import validate_card
from dgx_lab.pipeline import run_pipeline

SECRET = "sk-test-0123456789abcdef"


def _card(**endpoint: Any) -> dict[str, Any]:
    return {
        "id": "remote",
        "name": "Remote",
        "engine": "openai",
        "served_name": "remote",
        "endpoint": endpoint,
    }


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    endpoints._APPROVED.clear()
    endpoints._PLAIN.clear()
    endpoints.forget_ollama_tags()
    monkeypatch.delenv("OLLAMA_HOST", raising=False)


def test_ollama_host_forms(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ollama_base_url() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11500")
    assert ollama_base_url() == "http://127.0.0.1:11500"
    monkeypatch.setenv("OLLAMA_HOST", "https://gpu-box.internal")
    assert ollama_base_url() == "https://gpu-box.internal:11434"


def test_url_policy() -> None:
    assert check_url("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234"
    with pytest.raises(ValueError, match="allow_remote"):
        check_url("https://api.example.com")
    with pytest.raises(ValueError, match="https"):
        check_url("http://10.0.0.5:8000", allow_remote=True)
    assert check_url("http://10.0.0.5:8000", allow_remote=True, insecure_http=True) == "http://10.0.0.5:8000"
    with pytest.raises(ValueError, match="http"):
        check_url("ftp://x")


def test_low_level_guard_only_passes_approved_remotes() -> None:
    assert_callable("http://localhost:8000")
    with pytest.raises(ValueError, match="refusing"):
        assert_callable("https://api.example.com")
    resolve(
        _card(base_url="https://api.example.com", allow_remote=True), default_base_url="", default_token=""
    )
    assert_callable("https://api.example.com/v1")


def test_resolve_reads_the_key_from_env_only(monkeypatch: pytest.MonkeyPatch) -> None:
    card = _card(
        base_url="https://api.example.com", allow_remote=True, api_key_env="REMOTE_KEY", model="org/m"
    )
    with pytest.raises(ValueError, match="REMOTE_KEY"):
        resolve(card, default_base_url="", default_token="")
    monkeypatch.setenv("REMOTE_KEY", SECRET)
    ep = resolve(card, default_base_url="", default_token="")
    assert (ep.base_url, ep.token, ep.model, ep.needs_swap, ep.remote) == (
        "https://api.example.com",
        SECRET,
        "org/m",
        False,
        True,
    )
    vllm = resolve(
        {"id": "q", "engine": "vllm", "served_name": "q"},
        default_base_url="http://127.0.0.1:8000",
        default_token="t",
    )
    assert vllm.needs_swap and vllm.base_url == "http://127.0.0.1:8000"
    local = resolve(_card(base_url="http://127.0.0.1:1234"), default_base_url="", default_token="")
    assert local.token == NO_KEY and not local.remote


def test_vllm_only_fields_dropped_for_plain_openai_servers() -> None:
    resolve(_card(base_url="http://127.0.0.1:1234"), default_base_url="", default_token="")
    plain = adapt_payload(
        "http://127.0.0.1:1234", {"chat_template_kwargs": {"enable_thinking": False}, "model": "m"}
    )
    assert plain == {"model": "m"}
    resolve(_card(base_url="http://127.0.0.1:9000", server="vllm"), default_base_url="", default_token="")
    kept = adapt_payload("http://127.0.0.1:9000", {"chat_template_kwargs": {"enable_thinking": False}})
    assert "chat_template_kwargs" in kept


def test_card_validation_refuses_inline_keys_and_unapproved_remotes() -> None:
    base = {"id": "r", "name": "R", "engine": "openai"}
    with pytest.raises(ValueError, match="api_key_env"):
        validate_card({**base, "endpoint": {"base_url": "https://x.io", "api_key": SECRET}})
    with pytest.raises(ValueError, match="allow_remote"):
        validate_card({**base, "endpoint": {"base_url": "https://x.io"}})
    with pytest.raises(ValueError, match="base_url is required"):
        validate_card({**base, "endpoint": {}})
    with pytest.raises(ValueError, match="vllm models only"):
        validate_card(
            {**base, "endpoint": {"base_url": "http://127.0.0.1:1"}, "serve": {"max_model_len": 4096}}
        )
    ok = validate_card(
        {**base, "endpoint": {"base_url": "https://x.io/", "allow_remote": True, "api_key_env": "X_KEY"}}
    )
    assert ok["endpoint"] == {"base_url": "https://x.io", "api_key_env": "X_KEY", "allow_remote": True}
    assert (
        validate_card({"id": "o", "name": "O", "engine": "ollama", "endpoint": {"model": "qwen3:8b"}})[
            "engine"
        ]
        == "ollama"
    )


def test_readiness_and_ollama_latest_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, **_: Any) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "qwen3:latest"}]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(endpoints.httpx, "get", fake_get)
    card = {"id": "o", "engine": "ollama", "served_name": "qwen3", "endpoint": {"model": "qwen3"}}
    assert endpoints.readiness(card) == (True, None)
    missing = {**card, "endpoint": {"model": "llama3"}}
    ready, blocker = endpoints.readiness(missing)
    assert not ready and "not pulled" in str(blocker)


def test_ollama_pull_streams_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        {"status": "pulling manifest"},
        {"status": "downloading", "completed": 5, "total": 10},
        {"status": "success"},
    ]
    body = "\n".join(json.dumps(line) for line in lines).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/pull"
        assert json.loads(request.content)["model"] == "qwen3:0.6b"
        return httpx.Response(200, content=body)

    mock = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        endpoints.httpx, "stream", lambda method, url, **kw: mock.stream(method, url, json=kw.get("json"))
    )
    seen: list[tuple[int, int, str]] = []
    out = endpoints.ollama_pull("qwen3:0.6b", on_progress=lambda d, t, m: seen.append((d, t, m)))
    assert out["status"] == "success"
    assert (5, 10, "downloading") in seen


def _endpoint_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "model-configs"
    models.mkdir()
    (models / "remote.yaml").write_text(
        "id: remote\nname: Remote\nrole: serve\nengine: openai\nserved_name: remote\n"
        "endpoint:\n  base_url: https://api.example.com\n  model: org/model-1\n"
        "  api_key_env: REMOTE_KEY\n  allow_remote: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.models_config_dir", lambda root=None: models)


def test_run_goes_to_the_card_endpoint_and_never_stores_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REMOTE_KEY", SECRET)
    _endpoint_catalog(tmp_path, monkeypatch)
    lab = make_dataset(tmp_path, monkeypatch)

    def fake_predict(runner: str, row: dict, **kwargs: Any) -> tuple[str, float, int, int]:
        assert runner == "endpoint"
        assert kwargs["base_url"] == "https://api.example.com"
        assert kwargs["token"] == SECRET
        assert kwargs["model"] == "org/model-1"
        return str(row.get("reference") or ""), 2.0, 1, 3

    scored = run_pipeline(
        model_id="remote", dataset_id="tickets", split="gold", root=lab, predictor=fake_predict
    )
    assert scored["metrics"]["engine"] == "openai"
    assert scored["metrics"]["success_rate"] == 1.0
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert SECRET not in path.read_text(encoding="utf-8", errors="ignore"), path


def test_probe_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("REMOTE_KEY", SECRET)
    _endpoint_catalog(tmp_path, monkeypatch)

    def fake_get(url: str, **_: Any) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "org/model-1"}]}, request=httpx.Request("GET", url))

    def fake_post(url: str, **kw: Any) -> httpx.Response:
        assert kw["headers"]["Authorization"] == f"Bearer {SECRET}"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(endpoints.httpx, "get", fake_get)
    monkeypatch.setattr(endpoints.httpx, "post", fake_post)
    client = TestClient(create_app())
    body = client.post("/api/models/remote/probe").json()
    assert body["ok"] and body["reply"] == "ok" and body["remote"] is True
    assert SECRET not in json.dumps(body)
    listed = {m["id"]: m for m in client.get("/api/models").json()["models"]}
    assert listed["remote"]["endpoint"]["key_set"] is True
    assert SECRET not in json.dumps(listed["remote"])
    assert listed["remote"]["needs_swap"] is False

    def refused(url: str, **_: Any) -> httpx.Response:
        return httpx.Response(404, text="model not found", request=httpx.Request("POST", url))

    def down(url: str, **_: Any) -> httpx.Response:
        raise httpx.ConnectError("[Errno 111] Connection refused")

    monkeypatch.setattr(endpoints.httpx, "post", refused)
    failed = client.post("/api/models/remote/probe").json()
    assert failed["ok"] is False and failed["error"] == "chat request failed: HTTP 404 model not found"
    monkeypatch.setattr(endpoints.httpx, "post", down)
    failed = client.post("/api/models/remote/probe").json()
    assert failed["ok"] is False and "could not connect" in failed["error"] and "Errno" not in failed["error"]


def test_trusted_hosts_count_as_local_in_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="allow_remote"):
        check_url("http://host.docker.internal:11434")
    monkeypatch.setenv("DGX_LAB_TRUSTED_HOSTS", "host.docker.internal, ollama")
    assert check_url("http://host.docker.internal:11434") == "http://host.docker.internal:11434"
    assert_callable("http://ollama:11434")
