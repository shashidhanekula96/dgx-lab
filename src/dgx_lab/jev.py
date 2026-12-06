# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""JEV System 1: one token, verbalizer logprobs, client-side bias and temperature."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx

CHOICE_CAP = 16
KINDS = ("noul", "choice", "score")
LETTERS = "ABCDEFGHIJKLMNOP"


def jev_head_ready(model_dir: str | Path) -> bool:
    """True when System 1 files are on disk. Play still needs the jev-decision LoRA on loopback."""
    root = Path(model_dir)
    head_path = root / "adapter_vllm" / "decision_head.json"
    if not head_path.exists():
        head_path = root / "judge_config.json"
    return head_path.is_file() and (root / "calibration.json").is_file()


def load_jev_head(model_dir: str | Path) -> dict[str, Any]:
    root = Path(model_dir)
    head_path = root / "adapter_vllm" / "decision_head.json"
    if not head_path.exists():
        head_path = root / "judge_config.json"
    cal_path = root / "calibration.json"
    if not head_path.exists() or not cal_path.exists():
        raise ValueError(f"JEV decision head is missing under {root}")
    head = json.loads(head_path.read_text(encoding="utf-8"))
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    return {
        "bias": [float(value) for value in head["bias"]],
        "verbalizer_ids": [int(value) for value in head["verbalizer_ids"]],
        "ranges": {key: list(span) for key, span in (head.get("slots") or {}).get("ranges", {}).items()},
        "temperature": {key: float(value) for key, value in (calibration.get("per_kind") or {}).items()},
    }


def jev_prompt(kind: str, state: str, question: str, options: list[str]) -> str:
    if kind == "noul":
        options = ["false", "true"]
    elif kind == "score":
        options = [str(index) for index in range(6)]
    if kind == "choice":
        lines = [f"{LETTERS[index]}) {option}" for index, option in enumerate(options)]
    else:
        lines = options
    return (
        f"[kind] {kind}\n[state] {state}\n[question] {question}\n[options]\n"
        + "\n".join(lines)
        + "\n[decision]:"
    )


def parse_top_logprobs(raw: Any) -> dict[int, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[int, float] = {}
    for key, value in raw.items():
        text = str(key)
        token_id = int(text.split(":")[-1]) if ":" in text else int(text)
        out[token_id] = float(value)
    return out


def jev_distribution(
    kind: str, options: list[str], logprobs: dict[int, float], head: dict[str, Any]
) -> dict[str, float]:
    start = int(head["ranges"][kind][0])
    ids = list(head["verbalizer_ids"][start : start + len(options)])
    temperature = float(head["temperature"].get(kind) or 1.0)
    logits = []
    for index, token_id in enumerate(ids):
        bias = float(head["bias"][start + index])
        logits.append((logprobs.get(token_id, -1e9) + bias) / temperature)
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = sum(weights) or 1.0
    return {option: weight / total for option, weight in zip(options, weights, strict=False)}


def jev_answer(kind: str, options: list[str], dist: dict[str, float]) -> dict[str, Any]:
    if kind == "noul":
        return {"type": "noul", "noul": float(dist.get("true") or 0.0)}
    best = max(dist, key=dist.get)
    return {"type": "choice", "choice": best, "probabilities": dist}


class JevClient:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        base_url: str,
        token: str,
        served_name: str = "jev-decision",
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.startswith("http://127.0.0.1") and not base_url.startswith("http://localhost"):
            raise ValueError("JEV System 1 requires a loopback base_url")
        self.head = load_jev_head(model_dir)
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.served_name = served_name
        self.client = client

    def decide(
        self, kind: str, state: str, question: str, options: list[str] | None = None
    ) -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(f"Unknown JEV kind: {kind}")
        if kind == "choice":
            if not options:
                raise ValueError("JEV choice needs options")
            if len(options) > CHOICE_CAP:
                raise ValueError(f"JEV choice supports at most {CHOICE_CAP} options")
        elif kind == "noul":
            options = ["false", "true"]
        else:
            options = [str(index) for index in range(6)]
        start = int(self.head["ranges"][kind][0])
        ids = list(self.head["verbalizer_ids"][start : start + len(options)])
        prompt = jev_prompt(kind, state, question, options)
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        payload = {
            "model": self.served_name,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1.0,
            "logprobs": len(options),
            "allowed_token_ids": ids,
            "add_special_tokens": False,
            "return_tokens_as_token_ids": True,
        }

        def _post(http: httpx.Client) -> dict[str, Any]:
            response = http.post(f"{self.base_url}/v1/completions", headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

        if self.client is not None:
            body = _post(self.client)
        else:
            with httpx.Client(timeout=120.0) as http:
                body = _post(http)
        raw = (((body.get("choices") or [{}])[0].get("logprobs") or {}).get("top_logprobs") or [{}])[0]
        dist = jev_distribution(kind, options, parse_top_logprobs(raw), self.head)
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        completion = usage.get("completion_tokens")
        prompt = usage.get("prompt_tokens")
        return {
            "answer": jev_answer(kind, options, dist),
            "completion_tokens": int(completion) if completion is not None else 1,
            "prompt_tokens": int(prompt) if prompt is not None else None,
        }

    def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        completion = 0
        prompt_total = 0
        saw_prompt = False
        for qid, spec in questions.items():
            kind = str(spec.get("type") or "choice")
            question = str(spec.get("instructions") or "")
            criteria = spec.get("criteria") or {}
            options = list(criteria.keys()) if isinstance(criteria, dict) else None
            decided = self.decide(kind, state, question, options)
            answers[qid] = decided["answer"]
            completion += int(decided.get("completion_tokens") or 1)
            if decided.get("prompt_tokens") is not None:
                prompt_total += int(decided["prompt_tokens"])
                saw_prompt = True
        return {
            "answers": answers,
            "completion_tokens": completion,
            "prompt_tokens": prompt_total if saw_prompt else None,
        }
