# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""LLM-as-judge scoring through an OpenAI-compatible endpoint (the lab's vLLM, Ollama, or a configured endpoint).

Every rubric is a versioned file in ``configs/judges/<id>.yaml``: ``kind: score`` asks for a 1-5 verdict,
``kind: json`` asks for a structured reply (claims, per-criterion scores, a pairwise winner). Run meta records
the rubric id and the SHA-256 of its prompt, so a score is only compared with scores from the same rubric.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import httpx

from dgx_lab.endpoints import adapt_payload, assert_callable
from dgx_lab.paths import load_yaml

_HTTP_LIMITS = httpx.Limits(max_keepalive_connections=8, max_connections=8)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)
_LABELLED = re.compile(r"\b(?:score|rating)\b\W{0,3}[:=]?\s*([1-5])(?!\d)", re.IGNORECASE)
_RUBRIC_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
PASS_SCORE = 4
# The judge library picks a score rubric by task; any other task uses the generic one.
TASK_RUBRICS = ("summarize", "extract")


def judges_dir() -> Path:
    from dgx_lab.experiments import repo_root

    return repo_root() / "configs" / "judges"


@cache
def load_rubric(rubric_id: str) -> dict[str, Any]:
    """``{id, kind: score|json, description, prompt}``. The prompt is a ``str.format`` template."""
    if not _RUBRIC_ID.fullmatch(rubric_id or ""):
        raise ValueError(f"invalid judge rubric id: {rubric_id!r}")
    path = judges_dir() / f"{rubric_id}.yaml"
    if not path.is_file():
        raise ValueError(f"Unknown judge rubric: {rubric_id}")
    raw = load_yaml(path)
    if raw.get("kind") not in {"score", "json"} or not isinstance(raw.get("prompt"), str):
        raise ValueError(f"{path.name} needs kind score|json and a prompt")
    return raw


def list_rubrics() -> list[dict[str, Any]]:
    return [load_rubric(path.stem) for path in sorted(judges_dir().glob("*.yaml"))]


def rubric_sha(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def _rubric_name(task: str) -> str:
    return task if task in TASK_RUBRICS else "generic"


def judge_meta(task: str, judge_model: str, rubrics: list[str] | None = None) -> dict[str, Any]:
    """Provenance for run meta. ``rubrics`` lists every rubric a multi-step judge used."""
    if rubrics:
        return {
            "judge_model": judge_model,
            "judge_rubric": ",".join(rubrics),
            "judge_rubric_sha": rubric_sha("".join(load_rubric(name)["prompt"] for name in rubrics)),
            "judge_rubrics": {name: rubric_sha(load_rubric(name)["prompt"]) for name in rubrics},
        }
    name = _rubric_name(task)
    return {
        "judge_model": judge_model,
        "judge_rubric_sha": rubric_sha(load_rubric(name)["prompt"]),
        "judge_rubric": name,
    }


def parse_verdict(text: str) -> tuple[int, str] | None:
    """Return (score 1-5, reason) or None when no verdict can be found."""
    body = _THINK.sub("", text or "")
    fenced = _FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    body = body.strip()
    for candidate in [body, *_OBJECT.findall(body)]:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict) and "score" in data:
            try:
                score = int(round(float(data["score"])))
            except (TypeError, ValueError):
                continue
            if 1 <= score <= 5:
                return score, str(data.get("reason") or "")
        elif isinstance(data, (int, float)) and not isinstance(data, bool) and 1 <= int(data) <= 5:
            return int(data), ""
    # Without JSON, accept only a labelled score ("Score: 4", a truncated '"score": 2, ...').
    # A bare digit in prose ("misses 3 of the points") is not a verdict.
    match = _LABELLED.search(body)
    if match:
        return int(match.group(1)), body[:200]
    return None


def parse_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in a reply, fenced or not, after any reasoning block."""
    body = _THINK.sub("", text or "")
    fenced = _FENCE.search(body)
    if fenced:
        body = fenced.group(1)
    body = body.strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def complete(
    content: str,
    *,
    base_url: str,
    token: str,
    judge_model: str,
    client: httpx.Client | None = None,
    max_tokens: int = 256,
) -> str:
    """One deterministic judge call; returns the reply text."""
    assert_callable(base_url)
    if not token:
        raise ValueError("DGX_LAB_API_TOKEN is required for the judge")
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    adapt_payload(base_url, payload)

    def _post(http: httpx.Client) -> dict[str, Any]:
        response = http.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    if client is not None:
        body = _post(client)
    else:
        with httpx.Client(timeout=120.0, limits=_HTTP_LIMITS) as http:
            body = _post(http)
    return str(body["choices"][0]["message"].get("content") or "")


def ask_json(
    rubric_id: str, values: dict[str, Any], *, max_tokens: int = 1024, **http: Any
) -> dict[str, Any] | None:
    """Fill a ``kind: json`` rubric and return the parsed object, or None when the reply holds none."""
    template = load_rubric(rubric_id)["prompt"]
    return parse_object(complete(template.format(**values), max_tokens=max_tokens, **http))


def _verdict_fields(reply: str) -> dict[str, Any]:
    verdict = parse_verdict(reply)
    if verdict is None:
        return {
            "judge_score": 0.0,
            "judge_reason": reply.strip()[:200],
            "judge_ok": False,
            "judge_format_ok": False,
        }
    score, reason = verdict
    return {
        "judge_score": (score - 1) / 4.0,
        "judge_reason": reason,
        "judge_ok": score >= PASS_SCORE,
        "judge_format_ok": True,
    }


def ask_score(rubric_id: str, values: dict[str, Any], **http: Any) -> dict[str, Any]:
    """Fill a ``kind: score`` rubric: judge_score in 0..1, judge_reason, judge_ok, judge_format_ok."""
    template = load_rubric(rubric_id)["prompt"]
    return _verdict_fields(complete(template.format(**values), **http))


def judge_case(
    prediction: str,
    reference: str,
    prompt: str,
    *,
    task: str,
    base_url: str,
    token: str,
    judge_model: str,
    client: httpx.Client | None = None,
    max_tokens: int = 256,
    rubric: str | None = None,
) -> dict[str, Any]:
    return ask_score(
        rubric or _rubric_name(task),
        {"prompt": prompt or "", "reference": reference or "", "prediction": prediction or ""},
        base_url=base_url,
        token=token,
        judge_model=judge_model,
        client=client,
        max_tokens=max_tokens,
    )


def judge_cases(
    cases: list[dict[str, Any]],
    *,
    task: str,
    judge_model: str,
    base_url: str,
    token: str,
    on_row: Callable[[int, dict[str, Any]], None] | None = None,
    client: httpx.Client | None = None,
    rubric: str | None = None,
) -> list[dict[str, Any]]:
    """Add judge fields to each case on one shared HTTP client. on_row(index, case) fires per case."""
    http = client or httpx.Client(timeout=120.0, limits=_HTTP_LIMITS)
    out: list[dict[str, Any]] = []
    try:
        for index, case in enumerate(cases):
            verdict = judge_case(
                str(case.get("prediction") or ""),
                str(case.get("reference") or ""),
                str(case.get("prompt") or ""),
                task=task,
                base_url=base_url,
                token=token,
                judge_model=judge_model,
                client=http,
                rubric=rubric,
            )
            row = {**case, **verdict}
            out.append(row)
            if on_row is not None:
                on_row(index, row)
    finally:
        if client is None:
            http.close()
    return out
