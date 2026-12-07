# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Plain-language scoring and gate copy. Formulas are unchanged; names stay honest."""

from __future__ import annotations

from typing import Any

TASK_RULES: dict[str, str] = {
    "categorize": "A case passes when the normalized predicted label equals the reference.",
    "route": "A case passes when the normalized predicted label equals the reference.",
    "extract": "A case passes when the reference equals the prediction or is contained in it.",
    "summarize": "A case passes when whitespace token F1 is at least 0.35. rouge1 is that same token F1, not official ROUGE.",
    "probability": "A case passes when the first token parses as a probability in [0, 1] and absolute error is at most 0.10.",
    "decide": "A case passes when the life clears its campaign: the courier reaches 2 goals, or the snake eats 2 foods, inside the step budget.",
    "instruct": "A case passes when every listed instruction check holds.",
    "toolcall": "A case passes when the function name and arguments match the reference.",
}

GATE_HOW: dict[str, str] = {
    "success_rate": "Fraction of cases that met the task rule above.",
    "exact_match": "Fraction of cases with an exact match (extract also counts containment).",
    "mean_f1": "Mean per-case F1. Labels are 1 or 0. Summaries are token F1.",
    "format_validity_rate": "Fraction of predictions that are non-empty after normalization.",
    "mean_latency_ms": "Mean time to produce one prediction, including oracle and baseline (baseline latency is 0).",
    "p95_latency_ms": "95th percentile of per-case latency_ms.",
    "tokens_per_second": "Generated tokens divided by model time. A decision run counts one token per case.",
    "one_minus_brier": "One minus mean squared error of the parsed probability. Higher is better.",
    "mean_return": "Mean episodic return. Higher is better.",
    "invalid_action_rate": "Mean fraction of illegal actions. Lower is better.",
    "mean_steps": "Mean actions taken in an episode.",
    "mean_survival_steps": "Mean actions until the life ends.",
    "mean_levels_cleared": "Mean levels cleared. Snake counts one level per two foods. Courier counts one level per goal.",
    "mean_score": "Mean foods eaten or goals reached.",
    "mean_decision_latency_ms": "Mean time to choose one action.",
    "p95_decision_latency_ms": "95th percentile of per-action decision time.",
    "instruction_accuracy": "Mean fraction of instruction checks that passed.",
    "name_accuracy": "Fraction of tool calls whose function name matches.",
    "accuracy": "Same as exact_match for label tasks.",
    "rouge1": "Mean token unigram F1, stored as rouge1. Not the official ROUGE-1 implementation.",
}

METRIC_LABELS: dict[str, str] = {
    "rouge1": "ROUGE-1 (token unigram F1, not official ROUGE)",
    "success_rate": "Success rate (task rule)",
    "exact_match": "Exact match",
    "mean_f1": "Mean F1",
    "format_validity_rate": "Format validity (non-empty)",
    "mean_latency_ms": "Mean latency (ms)",
    "p95_latency_ms": "P95 latency (ms)",
    "tokens_per_second": "Tokens per second",
    "one_minus_brier": "1 − Brier",
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "mean_return": "Mean return",
    "invalid_action_rate": "Invalid action rate",
    "mean_steps": "Mean steps",
    "mean_survival_steps": "Mean survival (steps)",
    "mean_levels_cleared": "Mean levels cleared",
    "mean_score": "Mean score",
    "mean_decision_latency_ms": "Mean decision latency (ms)",
    "p95_decision_latency_ms": "P95 decision latency (ms)",
    "instruction_accuracy": "Instruction accuracy",
    "name_accuracy": "Name accuracy",
}


def n_caveat(n: int | None) -> str | None:
    if not n or n <= 0:
        return None
    if n >= 200:
        return None
    points = 100.0 / n
    return f"n={n}. One miss moves a rate by about {points:.1f} percentage points."


def scoring_explain(task: str, library: dict[str, Any] | None, n: int | None) -> dict[str, Any]:
    definitions = (library or {}).get("definitions") or {}
    return {
        "task": task,
        "rule": TASK_RULES.get(task, "This task uses the default summarize token-F1 rule."),
        "primary": (library or {}).get("primary"),
        "library_id": (library or {}).get("id"),
        "definitions": definitions,
        "n": n,
        "caveat": n_caveat(n),
        "labels": METRIC_LABELS,
    }


def enrich_gates(gates: list[dict[str, Any]], n: int | None) -> list[dict[str, Any]]:
    caveat = n_caveat(n)
    out: list[dict[str, Any]] = []
    for gate in gates:
        name = str(gate.get("name") or "")
        item = dict(gate)
        item["how"] = GATE_HOW.get(name, item.get("description") or item.get("detail") or "")
        item["label"] = METRIC_LABELS.get(name, name)
        item["n"] = n
        if caveat and name not in {"mean_latency_ms", "p95_latency_ms", "tokens_per_second"}:
            item["caveat"] = caveat
        else:
            item["caveat"] = None
        if item.get("actual") is None:
            item["how"] = f"{item['how']} Missing metric — the gate fails."
        out.append(item)
    return out
