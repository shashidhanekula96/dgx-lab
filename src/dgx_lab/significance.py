# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Paired significance for two runs on the same cases. Stdlib only."""

from __future__ import annotations

import random
from math import comb, erfc, sqrt
from pathlib import Path
from typing import Any

from dgx_lab.report import _metrics
from dgx_lab.scoring import _primary_values
from dgx_lab.tracking import load_cases, load_run

BINARY_KEY = {
    "accuracy": "exact",
    "exact_match": "exact",
    "success_rate": "ok",
    "judge_score_mean": "judge_ok",
}
EXACT_LIMIT = 25


def _value(case: dict[str, Any], key: str) -> float:
    try:
        return _primary_values([case], key)[0]
    except ValueError:
        return float(case.get(key) or 0.0)


def _align(
    cases_a: list[dict[str, Any]], cases_b: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_id = {str(case["id"]): case for case in cases_b if case.get("id") is not None}
    return [
        (case, by_id[str(case["id"])])
        for case in cases_a
        if case.get("id") is not None and str(case["id"]) in by_id
    ]


def paired_bootstrap(
    cases_a: list[dict[str, Any]],
    cases_b: list[dict[str, Any]],
    metric_key: str,
    n: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    pairs = _align(cases_a, cases_b)
    diffs = [_value(a, metric_key) - _value(b, metric_key) for a, b in pairs]
    count = len(diffs)
    if not count:
        return {"n_paired": 0, "delta": None, "ci_low": None, "ci_high": None, "p_value": None}
    if not any(diffs):
        return {"n_paired": count, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=count)) / count for _ in range(n))
    at_most = sum(1 for m in means if m <= 0)
    at_least = sum(1 for m in means if m >= 0)
    return {
        "n_paired": count,
        "delta": sum(diffs) / count,
        "ci_low": means[int(0.025 * (n - 1))],
        "ci_high": means[int(0.975 * (n - 1))],
        "p_value": min(1.0, 2 * (min(at_most, at_least) + 1) / (n + 1)),
    }


def mcnemar(cases_a: list[dict[str, Any]], cases_b: list[dict[str, Any]], key: str = "ok") -> dict[str, Any]:
    pairs = _align(cases_a, cases_b)
    only_a = sum(1 for a, b in pairs if a.get(key) and not b.get(key))
    only_b = sum(1 for a, b in pairs if b.get(key) and not a.get(key))
    discordant = only_a + only_b
    if discordant == 0:
        p_value, method = 1.0, "exact"
    elif discordant < EXACT_LIMIT:
        tail = sum(comb(discordant, k) for k in range(min(only_a, only_b) + 1))
        p_value, method = min(1.0, 2 * tail / 2**discordant), "exact"
    else:
        chi2 = (abs(only_a - only_b) - 1) ** 2 / discordant
        p_value, method = erfc(sqrt(chi2 / 2)), "chi2"
    return {
        "n_paired": len(pairs),
        "a_only": only_a,
        "b_only": only_b,
        "discordant": discordant,
        "method": method,
        "p_value": p_value,
    }


def significance_for_cases(
    cases_a: list[dict[str, Any]], cases_b: list[dict[str, Any]], primary: str | None
) -> dict[str, Any]:
    metric = primary or "success_rate"
    boot = paired_bootstrap(cases_a, cases_b, metric)
    return {
        "metric": metric,
        **boot,
        "tie": boot["n_paired"] == 0 or boot["ci_low"] <= 0 <= boot["ci_high"],
        "mcnemar": mcnemar(cases_a, cases_b, BINARY_KEY.get(metric, "ok")),
    }


def _primary(run_path: Path) -> str | None:
    metrics = _metrics(run_path)
    return str(metrics["primary"]) if metrics and metrics.get("primary") else None


def compare_significance(run_a: str, run_b: str, root: Path | None = None) -> dict[str, Any]:
    left = load_run(run_a, root)
    right = load_run(run_b, root)
    primary = _primary(left["path"]) or _primary(right["path"])
    out = significance_for_cases(load_cases(left["path"]), load_cases(right["path"]), primary)
    return {"a": run_a, "b": run_b, **out}
