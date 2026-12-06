# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""RAGAS-style metrics for grounded answers, scored by the local judge model. No ragas or langchain.

Each metric is one or two judge calls with a versioned rubric from ``configs/judges``:

- faithfulness: claims in the answer that the contexts support, over all claims (rag-claims, rag-verify)
- answer_relevancy: how directly the answer addresses the question, 1-5 mapped to 0..1 (rag-relevancy)
- context_precision: rank-weighted share of contexts useful for the reference answer (rag-context-use)
- context_recall: reference statements the contexts support, over all statements (rag-recall)
- answer_correctness: F1 of facts matched against the reference answer (rag-correctness)
"""

from __future__ import annotations

from typing import Any

from dgx_lab.judge import ask_json, ask_score

RUBRICS = ["rag-claims", "rag-verify", "rag-relevancy", "rag-context-use", "rag-recall", "rag-correctness"]
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")
FAITHFUL_BAR = 0.8
RELEVANT_BAR = 0.75


def contexts_of(row: dict[str, Any]) -> list[str]:
    fields = row.get("fields") or {}
    raw = fields.get("contexts")
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    single = fields.get("context")
    return [str(single)] if single else []


def numbered(items: list[str]) -> str:
    return "\n".join(f"[{index}] {text}" for index, text in enumerate(items, start=1)) or "(none)"


def context_precision(useful: list[bool]) -> float:
    """Mean precision@k over the ranks k that hold a useful context; 0 when none is useful."""
    hits = 0
    total = 0.0
    for rank, flag in enumerate(useful, start=1):
        if flag:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def fact_f1(matched: int, extra: int, missing: int) -> float:
    denominator = matched + 0.5 * (extra + missing)
    return matched / denominator if denominator else 1.0


def score_rag_case(case: dict[str, Any], row: dict[str, Any], **http: Any) -> dict[str, Any]:
    """Judge one answered case. Unreadable judge replies score 0 and clear ``judge_format_ok``."""
    fields = row.get("fields") or {}
    question = str(fields.get("question") or case.get("prompt") or "")
    reference = str(case.get("reference") or "")
    prediction = str(case.get("prediction") or "")
    contexts = contexts_of(row)
    readable = True

    claims_reply = ask_json("rag-claims", {"question": question, "prediction": prediction}, **http)
    claims = [str(item) for item in (claims_reply or {}).get("claims") or [] if str(item).strip()]
    readable &= claims_reply is not None
    claim_rows: list[dict[str, Any]] = []
    if claims:
        verdicts = ask_json(
            "rag-verify", {"contexts": numbered(contexts), "claims": numbered(claims)}, **http
        )
        readable &= verdicts is not None
        by_index = {}
        for item in (verdicts or {}).get("verdicts") or []:
            if isinstance(item, dict) and isinstance(item.get("claim"), int):
                by_index[item["claim"]] = item
        for index, text in enumerate(claims, start=1):
            verdict = by_index.get(index) or {}
            source = verdict.get("context")
            claim_rows.append(
                {
                    "text": text,
                    "supported": verdict.get("supported") is True,
                    "context": source if isinstance(source, int) and 1 <= source <= len(contexts) else None,
                }
            )
        faithfulness = sum(1 for claim in claim_rows if claim["supported"]) / len(claim_rows)
    else:
        # An answer that asserts nothing cannot contradict its sources; relevancy is what catches it.
        faithfulness = 1.0 if claims_reply is not None else 0.0

    relevancy = ask_score("rag-relevancy", {"question": question, "prediction": prediction}, **http)
    readable &= relevancy["judge_format_ok"]

    useful_reply = ask_json(
        "rag-context-use",
        {"question": question, "reference": reference, "contexts": numbered(contexts)},
        **http,
    )
    useful = [item is True for item in (useful_reply or {}).get("useful") or []][: len(contexts)]
    readable &= useful_reply is not None

    recall_reply = ask_json(
        "rag-recall", {"question": question, "reference": reference, "contexts": numbered(contexts)}, **http
    )
    statements = [item for item in (recall_reply or {}).get("statements") or [] if isinstance(item, dict)]
    readable &= recall_reply is not None
    recall = (
        sum(1 for item in statements if item.get("attributed") is True) / len(statements)
        if statements
        else 0.0
    )

    facts = ask_json(
        "rag-correctness", {"question": question, "reference": reference, "prediction": prediction}, **http
    )
    readable &= facts is not None
    correctness = (
        fact_f1(*(len((facts or {}).get(key) or []) for key in ("matched", "extra", "missing")))
        if facts is not None
        else float(case.get("f1") or 0.0)
    )

    scores = {
        "faithfulness": faithfulness,
        "answer_relevancy": float(relevancy["judge_score"]),
        "context_precision": context_precision(useful),
        "context_recall": recall,
        "answer_correctness": correctness,
    }
    return {
        **scores,
        "claims": claim_rows,
        "contexts_useful": useful,
        "judge_score": sum(scores.values()) / len(scores),
        "judge_reason": relevancy["judge_reason"],
        "judge_format_ok": readable,
        "judge_ok": faithfulness >= FAITHFUL_BAR and scores["answer_relevancy"] >= RELEVANT_BAR,
        "ok": faithfulness >= FAITHFUL_BAR and scores["answer_relevancy"] >= RELEVANT_BAR,
    }
