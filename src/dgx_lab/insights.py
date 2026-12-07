# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Case-log insights: percentiles, length profiles, fail reasons, KPI catalog."""

from __future__ import annotations

from collections import Counter
from typing import Any

from dgx_lab.experiments import repo_root
from dgx_lab.explain import GATE_HOW, METRIC_LABELS, enrich_gates, n_caveat
from dgx_lab.kpis import load_kpi_config
from dgx_lab.scoring import _percentile

NESTED_METRIC_KEYS = {"kpi", "interval", "slices", "per_class", "confusion"}
FAIL_ORDER = (
    "empty_pred",
    "missing_gold",
    "format_fail",
    "wrong_label",
    "extract_miss",
    "prob_miss",
    "low_f1",
    "goal_miss",
    "crash",
    "constraint_miss",
    "tool_miss",
)


def fail_reason(case: dict[str, Any], task: str) -> str | None:
    if case.get("ok"):
        return None
    pred = str(case.get("prediction") or "").strip()
    ref = str(case.get("reference") or "").strip()
    if not pred:
        return "empty_pred"
    if not ref:
        return "missing_gold"
    if not case.get("format_ok"):
        return "format_fail"
    if task in {"categorize", "route"}:
        return "wrong_label"
    if task == "extract":
        return "extract_miss"
    if task == "probability":
        return "prob_miss"
    if task == "decide":
        return "crash" if case.get("crashed") else "goal_miss"
    if task == "instruct":
        return "constraint_miss"
    if task == "toolcall":
        return "tool_miss"
    return "low_f1"


def _summarize(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None, "p99": None}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "n": n,
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / n,
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
    }


def _histogram(values: list[float], bins: int = 8) -> list[dict[str, float | int]]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if lo == hi:
        return [{"lo": lo, "hi": hi, "n": len(values)}]
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - lo) / width))
        counts[index] += 1
    return [
        {"lo": lo + index * width, "hi": lo + (index + 1) * width, "n": counts[index]}
        for index in range(bins)
    ]


def _length_buckets(sizes: list[tuple[int, str]]) -> list[dict[str, Any]]:
    ranked = sorted(sizes, key=lambda item: (item[0], item[1]))
    n = len(ranked)
    if n == 0:
        return []
    names = ("short", "mid", "long")
    buckets: dict[str, list[int]] = {"short": [], "mid": [], "long": []}
    if n == 1:
        buckets["short"] = [ranked[0][0]]
    elif n == 2:
        buckets["short"] = [ranked[0][0]]
        buckets["long"] = [ranked[1][0]]
    else:
        for index, (size, _) in enumerate(ranked):
            buckets[names[min(2, (index * 3) // n)]].append(size)
    out: list[dict[str, Any]] = []
    for name in names:
        group = buckets[name]
        if not group:
            continue
        out.append({"name": name, "n": len(group), "mean_chars": sum(group) / len(group)})
    return out


def kpi_catalog(
    metrics: dict[str, Any] | None,
    library: dict[str, Any] | None,
    n: int | None,
) -> dict[str, Any]:
    metrics = metrics or {}
    applied = set((library or {}).get("gates") or [])
    scalars: list[dict[str, Any]] = []
    for name, value in metrics.items():
        if name in NESTED_METRIC_KEYS:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        scalars.append(
            {
                "name": name,
                "value": float(value),
                "label": METRIC_LABELS.get(name, name),
                "how": GATE_HOW.get(name, (library or {}).get("definitions", {}).get(name, "")),
            }
        )
    gates_cfg = load_kpi_config(repo_root() / "configs" / "kpis" / "tasks.yaml").get("gates") or {}
    by_name = {str(gate.get("name")): gate for gate in (metrics.get("kpi") or {}).get("gates") or []}
    catalog: list[dict[str, Any]] = []
    for name, spec in gates_cfg.items():
        if not isinstance(spec, dict):
            continue
        if name in applied:
            existing = by_name.get(name)
            if existing:
                item = dict(existing)
            else:
                threshold = spec.get("min", spec.get("max"))
                item = {
                    "name": name,
                    "ok": False,
                    "actual": None,
                    "threshold": threshold,
                    "comparator": ">=" if "min" in spec else "<=",
                    "detail": f"metric {name!r} missing",
                    "description": str(spec.get("description") or ""),
                }
                item = enrich_gates([item], n)[0]
            item["applied"] = True
            catalog.append(item)
        else:
            catalog.append(
                {
                    "name": name,
                    "label": METRIC_LABELS.get(name, name),
                    "applied": False,
                    "ok": None,
                    "actual": None,
                    "threshold": spec.get("min", spec.get("max")),
                    "comparator": ">=" if "min" in spec else "<=",
                    "how": GATE_HOW.get(name, str(spec.get("description") or "")),
                    "detail": "Not applied for this library.",
                    "caveat": None,
                    "n": n,
                }
            )
    return {"scalars": scalars, "gates": catalog, "caveat": n_caveat(n)}


def run_insights(
    cases: list[dict[str, Any]],
    *,
    task: str,
    library: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One linear pass over cases. Charts are summaries of collected lists."""
    n = len(cases)
    latencies: list[float] = []
    prompt_chars: list[float] = []
    prompt_tokens_ws: list[float] = []
    gold_chars: list[float] = []
    pred_chars: list[float] = []
    pred_tokens_ws: list[float] = []
    completion: list[float] = []
    prompt_tok: list[float] = []
    case_tps: list[float] = []
    size_ids: list[tuple[int, str]] = []
    gold_labels: Counter[str] = Counter()
    fail_counts: Counter[str] = Counter()
    passed = 0
    exact = 0
    format_ok = 0
    f1_sum = 0.0
    empty_gold = 0
    reasons: list[dict[str, str | None]] = []

    for case in cases:
        ident = str(case.get("id") or "")
        prompt = str(case.get("prompt") or "")
        gold = str(case.get("reference") or "")
        pred = str(case.get("prediction") or "")
        raw_latency = case.get("latency_ms")
        latency = float(raw_latency) if raw_latency is not None else None
        if latency is not None:
            latencies.append(latency)
        prompt_chars.append(float(len(prompt)))
        prompt_tokens_ws.append(float(len(prompt.split())))
        gold_chars.append(float(len(gold)))
        pred_chars.append(float(len(pred)))
        pred_tokens_ws.append(float(len(pred.split())))
        size_ids.append((len(prompt), ident))
        if not gold.strip():
            empty_gold += 1
        label = str(case.get("gold_label") or gold.strip().lower())
        if label and len(label.split()) <= 6:
            gold_labels[label] += 1
        if case.get("ok"):
            passed += 1
        if case.get("exact"):
            exact += 1
        if case.get("format_ok"):
            format_ok += 1
        f1_sum += float(case.get("f1") or 0.0)
        reason = fail_reason(case, task)
        reasons.append({"id": ident, "reason": reason})
        if reason:
            fail_counts[reason] += 1
        ctok = case.get("completion_tokens")
        if ctok is not None:
            completion.append(float(ctok))
            if latency is not None and latency > 0:
                case_tps.append(float(ctok) / (latency / 1000.0))
        ptok = case.get("prompt_tokens")
        if ptok is not None:
            prompt_tok.append(float(ptok))

    stack = [{"name": name, "n": int(fail_counts[name])} for name in FAIL_ORDER if fail_counts[name]]
    telemetry = {
        **_summarize(latencies),
        "histogram": _histogram(latencies),
        "total_latency_ms": sum(latencies),
        "cases_per_second": (len(latencies) / (sum(latencies) / 1000.0)) if sum(latencies) > 0 else None,
        "tokens_per_second": (sum(completion) / (sum(latencies) / 1000.0))
        if completion and sum(latencies) > 0
        else None,
        "tokens_per_second_p50": _percentile(sorted(case_tps), 0.50) if case_tps else None,
        "tokens_per_second_p95": _percentile(sorted(case_tps), 0.95) if case_tps else None,
        "completion_tokens": _summarize(completion) if completion else None,
        "prompt_tokens": _summarize(prompt_tok) if prompt_tok else None,
    }
    return {
        "n": n,
        "passed": passed,
        "failed": n - passed,
        "task": task,
        "fail_stack": stack,
        "fail_reasons": reasons,
        "telemetry": telemetry,
        "input": {
            "prompt_chars": _summarize(prompt_chars),
            "prompt_whitespace_tokens": _summarize(prompt_tokens_ws),
            "gold_chars": _summarize(gold_chars),
            "empty_gold": empty_gold,
            "prompt_length_buckets": _length_buckets(size_ids),
            "prompt_histogram": _histogram(prompt_chars),
            "gold_histogram": _histogram(gold_chars),
            "gold_labels": [{"label": key, "n": value} for key, value in gold_labels.most_common(24)],
        },
        "output": {
            "pred_chars": _summarize(pred_chars),
            "pred_whitespace_tokens": _summarize(pred_tokens_ws),
            "pred_histogram": _histogram(pred_chars),
            "exact": exact,
            "format_ok": format_ok,
            "format_ok_rate": (format_ok / n) if n else 0.0,
            "mean_f1": (f1_sum / n) if n else 0.0,
            "approx_tokens_chars_over_4": {
                "note": "approx, not tokenizer",
                "mean": ((sum(pred_chars) / n) / 4.0) if n else None,
            },
        },
        "kpi": kpi_catalog(metrics, library, n if n else None),
    }
