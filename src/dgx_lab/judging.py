# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""The judge pass of a run, whichever way its library judges.

A library opts in with ``judge_mode``:

- ``score``: one 1-5 verdict per case (``judge_rubric`` picks the rubric; default by task)
- ``rag``: the RAGAS-style metrics in :mod:`dgx_lab.rag_metrics`
- ``criteria``: 1-5 per named criterion, plus a two-order pairwise match against the reference when ``pairwise``

The pass runs inline after predictions, or later through :func:`dgx_lab.pipeline.rejudge_run` once the judge
model is served.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from dgx_lab.judge import PASS_SCORE, ask_json, judge_case, judge_meta
from dgx_lab.rag_metrics import RUBRICS as RAG_RUBRICS
from dgx_lab.rag_metrics import score_rag_case

MODES = ("score", "rag", "criteria")
JUDGE_WORKERS = 8
DEFAULT_CRITERIA = ["helpfulness", "accuracy", "coherence", "instruction following"]
_RUBRIC_PASS = (PASS_SCORE - 1) / 4.0


def judge_mode(library: dict[str, Any]) -> str | None:
    """How the library judges, or None for a deterministic library. The legacy ``judge`` pack is ``score``."""
    mode = library.get("judge_mode") or ("score" if library.get("id") == "judge" else None)
    if mode is not None and mode not in MODES:
        raise ValueError(f"library {library.get('id')} has unknown judge_mode {mode}")
    return mode


def rubrics_for(library: dict[str, Any]) -> list[str] | None:
    """The rubrics a library's judge pass uses, for run meta. None keeps the by-task score rubric."""
    mode = judge_mode(library)
    if mode == "rag":
        return list(RAG_RUBRICS)
    if mode == "criteria":
        return ["gen-criteria", "gen-pairwise"] if library.get("pairwise") else ["gen-criteria"]
    if mode == "score" and library.get("judge_rubric"):
        return [str(library["judge_rubric"])]
    return None


def provenance(library: dict[str, Any], task: str, judge_model: str) -> dict[str, Any]:
    return judge_meta(task, judge_model, rubrics_for(library))


def _criteria_scores(
    case: dict[str, Any], row: dict[str, Any], library: dict[str, Any], **http: Any
) -> dict[str, Any]:
    criteria = [
        str(name)
        for name in (row.get("fields") or {}).get("criteria") or library.get("criteria") or DEFAULT_CRITERIA
    ]
    reply = ask_json(
        "gen-criteria",
        {
            "prompt": str(case.get("prompt") or ""),
            "reference": str(case.get("reference") or "(none)"),
            "prediction": str(case.get("prediction") or ""),
            "criteria": "\n".join(f"- {name}" for name in criteria),
        },
        **http,
    )
    raw = (reply or {}).get("scores") or {}
    reasons = (reply or {}).get("reasons") or {}
    scores: dict[str, float] = {}
    for name in criteria:
        try:
            value = int(round(float(raw.get(name))))
        except (TypeError, ValueError):
            value = 1
        scores[name] = (min(5, max(1, value)) - 1) / 4.0
    rubric = sum(scores.values()) / len(scores)
    out: dict[str, Any] = {
        "criteria_scores": scores,
        "criteria_reasons": {name: str(reasons.get(name) or "") for name in criteria},
        "rubric_score": rubric,
        "judge_score": rubric,
        "judge_format_ok": reply is not None and all(name in raw for name in criteria),
        "judge_reason": "; ".join(f"{name}: {reasons[name]}" for name in criteria if reasons.get(name))[:400],
    }
    if library.get("pairwise") and str(case.get("reference") or "").strip():
        points = []
        verdicts = []
        for first, second, mine in (
            (case.get("prediction"), case.get("reference"), "A"),
            (case.get("reference"), case.get("prediction"), "B"),
        ):
            match = ask_json(
                "gen-pairwise",
                {
                    "prompt": str(case.get("prompt") or ""),
                    "first": str(first or ""),
                    "second": str(second or ""),
                },
                max_tokens=256,
                **http,
            )
            winner = str((match or {}).get("winner") or "").strip().upper()
            verdicts.append(
                {
                    "order": "candidate first" if mine == "A" else "reference first",
                    "winner": winner,
                    "reason": str((match or {}).get("reason") or ""),
                }
            )
            points.append(1.0 if winner == mine else 0.5 if winner == "TIE" else 0.0)
        out["pairwise"] = sum(points) / len(points)
        out["pairwise_verdicts"] = verdicts
    passed = rubric >= _RUBRIC_PASS and (
        case.get("ok") is not False or not int(case.get("checks_total") or 0)
    )
    out["judge_ok"] = rubric >= _RUBRIC_PASS
    out["ok"] = passed
    return out


def apply_judge(
    cases: list[dict[str, Any]],
    *,
    task: str,
    library: dict[str, Any],
    rows_by_id: dict[str, dict[str, Any]],
    judge_model: str,
    base_url: str,
    token: str,
    on_row: Callable[[int, dict[str, Any]], None] | None = None,
    workers: int = JUDGE_WORKERS,
) -> list[dict[str, Any]]:
    """Return the cases with judge fields added, in case order. ``on_row`` may raise to stop the pass."""
    mode = judge_mode(library)
    if mode is None:
        raise ValueError(f"library {library.get('id')} does not use a judge")
    client = httpx.Client(
        timeout=180.0, limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    )
    http = {"base_url": base_url, "token": token, "judge_model": judge_model, "client": client}

    def one(case: dict[str, Any]) -> dict[str, Any]:
        row = rows_by_id.get(str(case.get("id"))) or {}
        if mode == "rag":
            return {**case, **score_rag_case(case, row, **http)}
        if mode == "criteria":
            return {**case, **_criteria_scores(case, row, library, **http)}
        verdict = judge_case(
            str(case.get("prediction") or ""),
            str(case.get("reference") or ""),
            str(case.get("prompt") or ""),
            task=task,
            rubric=library.get("judge_rubric"),
            **http,
        )
        return {**case, **verdict}

    pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="judge")
    out: list[dict[str, Any]] = []
    try:
        for index, judged in enumerate(pool.map(one, cases)):
            out.append(judged)
            if on_row is not None:
                on_row(index, judged)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        client.close()
    return out
