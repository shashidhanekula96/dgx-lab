# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""JEV System 1 decode and pipeline attach."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dgx_lab.catalog import list_datasets
from dgx_lab.jev import jev_distribution, jev_head_ready, parse_top_logprobs
from dgx_lab.pipeline import run_pipeline

HEAD = {
    "bias": [0.0] * 24,
    "verbalizer_ids": list(range(24)),
    "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]},
    "temperature": {"noul": 1.0, "choice": 1.0, "score": 1.0},
}


def test_jev_choice_picks_the_highest_logprob() -> None:
    dist = jev_distribution("choice", ["Sports", "World"], {8: 0.0, 9: -3.0}, HEAD)
    assert dist["Sports"] > dist["World"]
    parsed = parse_top_logprobs({"token:8": 0.0, "token:9": -3.0})
    assert parsed[8] == 0.0


def test_jev_head_ready_needs_system1_files(tmp_path: Path) -> None:
    dest = tmp_path / "jev-9b"
    dest.mkdir()
    assert jev_head_ready(dest) is False
    (dest / "calibration.json").write_text("{}", encoding="utf-8")
    assert jev_head_ready(dest) is False
    adapter = dest / "adapter_vllm"
    adapter.mkdir()
    (adapter / "decision_head.json").write_text("{}", encoding="utf-8")
    assert jev_head_ready(dest) is True


def test_jev_run_on_rlcd_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
    list_datasets(lab_root=tmp_path, materialize=True)
    dest = tmp_path / "models" / "jev-9b"
    adapter = dest / "adapter_vllm"
    adapter.mkdir(parents=True)
    (dest / "model.safetensors").write_bytes(b"x")
    (adapter / "decision_head.json").write_text(
        json.dumps(
            {
                "bias": HEAD["bias"],
                "verbalizer_ids": HEAD["verbalizer_ids"],
                "slots": {"ranges": HEAD["ranges"]},
            }
        ),
        encoding="utf-8",
    )
    (dest / "calibration.json").write_text(json.dumps({"per_kind": HEAD["temperature"]}), encoding="utf-8")

    class Client:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def post(self, url: str, headers: dict[str, str] | None = None, json: dict | None = None) -> object:
            del url, headers
            assert json is not None
            assert json["model"] == "jev-decision"
            assert json["max_tokens"] == 1
            prompt = str(json["prompt"])
            token_id = 8
            if "striker" in prompt:
                token_id = 9
            elif "airline" in prompt:
                token_id = 10
            elif "runtime" in prompt:
                token_id = 11
            elif "UN mission" in prompt:
                token_id = 8

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    return {
                        "choices": [
                            {"logprobs": {"top_logprobs": [{str(token_id): 0.0, str(token_id + 1): -4.0}]}}
                        ]
                    }

            return Response()

    monkeypatch.setattr("dgx_lab.jev.httpx.Client", Client)
    scored = run_pipeline(
        model_id="jev-9b", dataset_id="rlcd-choice-large", split="gold", limit=4, root=tmp_path
    )
    assert scored["metrics"]["runner"] == "decision"
    assert scored["metrics"]["alignment"] == "rlcd"
    assert scored["metrics"]["engine"] == "jev"
    assert scored["metrics"]["n"] == 4
    assert scored["metrics"]["format_validity_rate"] == 1.0
    assert scored["metrics"]["success_rate"] == 1.0


def test_jev_run_on_rlcd_noul(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
    list_datasets(lab_root=tmp_path, materialize=True)
    dest = tmp_path / "models" / "jev-9b"
    adapter = dest / "adapter_vllm"
    adapter.mkdir(parents=True)
    (dest / "model.safetensors").write_bytes(b"x")
    (adapter / "decision_head.json").write_text(
        json.dumps(
            {
                "bias": HEAD["bias"],
                "verbalizer_ids": HEAD["verbalizer_ids"],
                "slots": {"ranges": HEAD["ranges"]},
            }
        ),
        encoding="utf-8",
    )
    (dest / "calibration.json").write_text(json.dumps({"per_kind": HEAD["temperature"]}), encoding="utf-8")
    gold = (
        (tmp_path / "datasets" / "rlcd-noul-large" / "gold.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[:4]
    )
    truths = {
        json.loads(line)["messages"][0]["content"].split("\n\n", 1)[-1]: float(json.loads(line)["reference"])
        >= 0.5
        for line in gold
    }

    class Client:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def post(self, url: str, headers: dict[str, str] | None = None, json: dict | None = None) -> object:
            del url, headers
            prompt = str((json or {}).get("prompt") or "")
            token_id = next((1 if yes else 0 for text, yes in truths.items() if text in prompt), 0)

            class Response:
                def raise_for_status(self) -> None:
                    return None

                def json(self) -> dict:
                    other = 0 if token_id == 1 else 1
                    return {
                        "choices": [{"logprobs": {"top_logprobs": [{str(token_id): 0.0, str(other): -8.0}]}}]
                    }

            return Response()

    monkeypatch.setattr("dgx_lab.jev.httpx.Client", Client)
    scored = run_pipeline(
        model_id="jev-9b", dataset_id="rlcd-noul-large", split="gold", limit=4, root=tmp_path
    )
    assert scored["metrics"]["task"] == "probability"
    assert scored["metrics"]["format_validity_rate"] == 1.0
    assert scored["metrics"]["one_minus_brier"] >= 0.99
