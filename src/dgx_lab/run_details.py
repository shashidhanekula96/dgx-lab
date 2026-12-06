# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Full detail for one stored run: settings, where the time went, energy, and why it scored as it did."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from dgx_lab.catalog import model_by_id
from dgx_lab.insights import FAIL_ORDER, fail_reason
from dgx_lab.libraries import get_library
from dgx_lab.prompts import get_prompt
from dgx_lab.report import build_report
from dgx_lab.scoring import _percentile
from dgx_lab.tracking import list_runs, load_cases, load_run, read_json, run_dir

SERIES_POINTS = 300
LATENCY_BUCKETS = 6
TOP_N = 10
PROMPT_CLIP = 400
LABEL_TASKS = {"categorize", "route"}
# Diagnosis thresholds: starting points, tuned on real runs.
SERIAL_PARALLELISM = 1.3
SUGGESTED_CONCURRENCY = 8
SHORT_OUTPUT_TOKENS = 4
LONG_OUTPUT_TOKENS = 32
UNEVEN_P95_RATIO = 2.0
SLOW_ROW_SIZE_RATIO = 1.5
PROMPT_COST_SHARE = 0.1
GENERATION_SHARE = 0.5
MIN_PROMPT_TOKEN_RANGE = 100
TRIM_QUANTILE = 0.99  # slopes ignore the slowest 1%: one stalled request must not set the trend
TRIM_MIN_ROWS = 50
MIN_BUCKET_ROWS = 3  # a bucket of one or two rows is noise; the slowest-rows table shows them
MAX_DISTINCT_BUCKETS = 8  # token counts with few distinct values get one bucket each


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def _clip(text: Any, limit: int = PROMPT_CLIP) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _seconds_between(start: Any, end: Any) -> float | None:
    try:
        return (datetime.fromisoformat(str(end)) - datetime.fromisoformat(str(start))).total_seconds()
    except ValueError:
        return None


def slope(xs: list[float], ys: list[float]) -> float | None:
    """Least-squares slope of ys on xs. None for fewer than three points or no spread in xs."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False)) / spread


def _sample(values: list[float], limit: int) -> list[list[float]]:
    if len(values) <= limit:
        return [[index, round(value, 3)] for index, value in enumerate(values)]
    last = len(values) - 1
    picks = sorted({round(i * last / (limit - 1)) for i in range(limit)})
    return [[index, round(values[index], 3)] for index in picks]


def _trimmed(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Pairs without the slowest 1% of requests, once there are enough rows for that to mean anything."""
    if len(pairs) < TRIM_MIN_ROWS:
        return pairs
    cutoff = _percentile(sorted(y for _, y in pairs), TRIM_QUANTILE)
    return [pair for pair in pairs if pair[1] <= cutoff]


def _bucket(chunk: list[tuple[float, float]]) -> dict[str, Any]:
    xs = [x for x, _ in chunk]
    return {
        "lo": min(xs),
        "hi": max(xs),
        "n": len(chunk),
        "mean_ms": round(sum(y for _, y in chunk) / len(chunk), 3),
    }


def _buckets(pairs: list[tuple[float, float]]) -> list[dict[str, Any]]:
    """Mean latency by token count: one bucket per value when there are few, else equal-count bins.

    Equal-width bins let a single long output stretch the axis. Buckets under ``MIN_BUCKET_ROWS``
    rows are left out.
    """
    if not pairs:
        return []
    ordered = sorted(pairs)
    values = sorted({x for x, _ in ordered})
    if len(values) <= MAX_DISTINCT_BUCKETS:
        chunks = [[pair for pair in ordered if pair[0] == value] for value in values]
    else:
        chunks, size, start = [], max(1, len(ordered) // LATENCY_BUCKETS), 0
        while start < len(ordered):
            end = min(len(ordered), start + size)
            while end < len(ordered) and ordered[end][0] == ordered[end - 1][0]:
                end += 1  # equal token counts stay in one bucket
            chunks.append(ordered[start:end])
            start = end
    return [
        _bucket(chunk) for chunk in chunks if len(chunk) >= MIN_BUCKET_ROWS or len(pairs) < MIN_BUCKET_ROWS
    ]


def _latency_summary(latencies: list[float]) -> dict[str, float | None]:
    if not latencies:
        return {"mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(latencies)
    return {
        "mean": round(sum(ordered) / len(ordered), 3),
        "p50": round(_percentile(ordered, 0.50), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "p99": round(_percentile(ordered, 0.99), 3),
        "max": round(ordered[-1], 3),
    }


def _tokens(cases: list[dict[str, Any]], key: str) -> list[float]:
    return [float(case[key]) for case in cases if _number(case.get(key)) is not None]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _thinking_on(generation: dict[str, Any], reasoning: bool) -> bool:
    return bool(generation) and reasoning and generation.get("thinking") is not False


def _no_thinking_mean(meta: dict[str, Any], root: Path | None) -> float | None:
    """Mean output tokens of the newest run of this model and dataset with thinking off."""
    for other in list_runs(root):
        generation = other.get("generation") if isinstance(other.get("generation"), dict) else {}
        if (
            other.get("run_id") != meta.get("run_id")
            and other.get("model_id") == meta.get("model_id")
            and other.get("dataset_id") == meta.get("dataset_id")
            and generation.get("thinking") is False
        ):
            mean = _mean(_tokens(load_cases(run_dir(str(other["run_id"]), root)), "completion_tokens"))
            if mean:
                return mean
    return None


def _slow_rows_text(cases: list[dict[str, Any]], slowest: list[dict[str, Any]]) -> str:
    for key, words in (("prompt_tokens", "long prompts"), ("completion_tokens", "long outputs")):
        overall = _mean(_tokens(cases, key))
        slow = _mean(_tokens(slowest, key))
        if overall and slow and slow >= SLOW_ROW_SIZE_RATIO * overall:
            return f"The slowest rows have {words}."
    return "The slowest rows are all the same size, so the wait is on the server, not the row."


def diagnose(
    timing: dict[str, Any],
    *,
    cases: list[dict[str, Any]],
    generation: dict[str, Any],
    reasoning: bool,
    mean_power_w: float | None,
    no_thinking_tokens: float | None = None,
) -> list[dict[str, str]]:
    """Plain-language findings. Each rule is one line; thresholds are the named constants above."""
    lines: list[dict[str, str]] = []
    latency = timing["latency_ms"]
    tokens = timing["tokens"]
    parallelism = timing.get("parallelism")
    completion_mean = tokens.get("completion_mean")
    p50, p95, mean_ms = latency.get("p50"), latency.get("p95"), latency.get("mean")
    uneven = bool(p50 and p95 and p95 / p50 > UNEVEN_P95_RATIO)
    if parallelism is not None and parallelism < SERIAL_PARALLELISM and timing.get("concurrency") == 1:
        power = f" (GPU averaged {mean_power_w:.0f} W)" if mean_power_w is not None else ""
        lines.append(
            {
                "level": "warn",
                "text": f"Requests ran one at a time. The server was idle between them{power}. "
                f"Set concurrency {SUGGESTED_CONCURRENCY} or more to score faster.",
            }
        )
    per_token = timing.get("ms_per_completion_token")
    share = per_token * completion_mean / mean_ms if per_token and completion_mean and mean_ms else 0.0
    if completion_mean is not None and completion_mean <= SHORT_OUTPUT_TOKENS and share < GENERATION_SHARE:
        lines.append(
            {
                "level": "info",
                "text": f"Each request is short ({completion_mean:.1f} output tokens). "
                "Time is per-request overhead, not generation.",
            }
        )
    if (
        per_token
        and per_token > 0
        and completion_mean
        and (completion_mean > LONG_OUTPUT_TOKENS or share >= GENERATION_SHARE)
    ):
        lines.append(
            {
                "level": "info",
                "text": f"Generation dominates: about {per_token:.{0 if per_token >= 10 else 1}f} ms per output token ({1000.0 / per_token:.0f} tokens/s), "
                f"about {min(share, 1.0) * 100:.0f}% of each request.",
            }
        )
    if _thinking_on(generation, reasoning) and completion_mean is not None:
        ratio = (
            f", {completion_mean / no_thinking_tokens:.0f} times a no-thinking run"
            if no_thinking_tokens
            else ""
        )
        lines.append(
            {"level": "warn", "text": f"Thinking is on. Outputs average {completion_mean:.0f} tokens{ratio}."}
        )
    if uneven:
        lines.append(
            {
                "level": "warn",
                "text": f"Latency is uneven (p95 is {p95 / p50:.1f} times p50). {_slow_rows_text(cases, timing['slowest'])}",
            }
        )
    per_prompt = timing.get("ms_per_100_prompt_tokens")
    prompt_sizes = _tokens(cases, "prompt_tokens")
    wide = bool(prompt_sizes) and max(prompt_sizes) - min(prompt_sizes) >= MIN_PROMPT_TOKEN_RANGE
    if per_prompt and mean_ms and wide and per_prompt >= PROMPT_COST_SHARE * mean_ms:
        lines.append({"level": "info", "text": f"Long prompts add {per_prompt:.0f} ms per 100 tokens."})
    return lines


def _timing(
    cases: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    profile: dict[str, Any],
    concurrency: int | None,
) -> dict[str, Any]:
    latencies = [float(case.get("latency_ms") or 0.0) for case in cases]
    rows = len(cases)
    model_time_s = sum(latencies) / 1000.0
    wall_s = _number(profile.get("scoring_wall_s")) or _seconds_between(
        profile.get("started_at"), profile.get("finished_at")
    )
    prompt_tokens = _tokens(cases, "prompt_tokens")
    completion_tokens = _tokens(cases, "completion_tokens")
    with_completion = [
        (float(c["completion_tokens"]), float(c.get("latency_ms") or 0.0))
        for c in cases
        if _number(c.get("completion_tokens")) is not None
    ]
    with_prompt = [
        (float(c["prompt_tokens"]), float(c.get("latency_ms") or 0.0))
        for c in cases
        if _number(c.get("prompt_tokens")) is not None
    ]
    trimmed_completion, trimmed_prompt = _trimmed(with_completion), _trimmed(with_prompt)
    per_token = slope([x for x, _ in trimmed_completion], [y for _, y in trimmed_completion])
    per_prompt = slope([x for x, _ in trimmed_prompt], [y for _, y in trimmed_prompt])
    ranked = sorted(cases, key=lambda case: float(case.get("latency_ms") or 0.0), reverse=True)[:TOP_N]
    rows_per_s = _number(profile.get("rows_per_s")) or (rows / wall_s if wall_s else None)
    divisor = concurrency or 1
    return {
        "started_at": profile.get("started_at"),
        "finished_at": profile.get("finished_at"),
        "wall_s": None if wall_s is None else round(wall_s, 3),
        "model_time_s": round(model_time_s, 3),
        "overhead_s": None if wall_s is None else round(max(0.0, wall_s - model_time_s / divisor), 3),
        "rows": rows,
        "rows_per_s": None if rows_per_s is None else round(rows_per_s, 3),
        "concurrency": concurrency,
        "parallelism": round(model_time_s / wall_s, 3) if wall_s else None,
        "load_s": _number(meta.get("load_s")),
        "latency_ms": _latency_summary(latencies),
        "tokens": {
            "prompt_total": int(sum(prompt_tokens)) if prompt_tokens else None,
            "completion_total": int(sum(completion_tokens)) if completion_tokens else None,
            "prompt_mean": None if not prompt_tokens else round(sum(prompt_tokens) / len(prompt_tokens), 3),
            "completion_mean": None
            if not completion_tokens
            else round(sum(completion_tokens) / len(completion_tokens), 3),
            "tokens_per_second_wall": round(sum(completion_tokens) / wall_s, 3)
            if completion_tokens and wall_s
            else None,
        },
        "ms_per_completion_token": None if per_token is None else round(per_token, 3),
        "ms_per_100_prompt_tokens": None if per_prompt is None else round(per_prompt * 100, 3),
        "series": _sample(latencies, SERIES_POINTS),
        "by_prompt_tokens": _buckets(with_prompt),
        "by_completion_tokens": _buckets(with_completion),
        "slowest": [
            {
                "id": case.get("id"),
                "latency_ms": case.get("latency_ms"),
                "prompt_tokens": case.get("prompt_tokens"),
                "completion_tokens": case.get("completion_tokens"),
                "ok": bool(case.get("ok")),
                "prompt": _clip(case.get("prompt")),
            }
            for case in ranked
        ],
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}"


def quality_summary(task: str, metrics: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    """One sentence on how the run scored, in the terms of its task."""
    n = len(cases) or int(metrics.get("n") or 0)
    passed = sum(1 for case in cases if case.get("ok"))
    interval = metrics.get("interval") if isinstance(metrics.get("interval"), dict) else {}
    low, high = _number(interval.get("low")), _number(interval.get("high"))
    primary = str(metrics.get("primary") or "")
    value = _number(metrics.get("primary_value"))
    if task in LABEL_TASKS:
        correct = sum(1 for case in cases if case.get("exact"))
        ci = f", 95% CI {_pct(low)} to {_pct(high)}" if low is not None and high is not None else ""
        return f"{correct} of {n} correct ({_pct(correct / n) if n else '0.0'}%{ci})"
    ci = f" (95% CI {low:.3f} to {high:.3f})" if low is not None and high is not None else ""
    if metrics.get("pending_judge"):
        return f"{n} answers saved; scores appear after the judge pass."
    if task == "rag" and metrics.get("faithfulness") is not None:
        return (
            f"Faithfulness {float(metrics['faithfulness']):.3f}{ci}; relevancy {float(metrics.get('answer_relevancy') or 0):.3f}, "
            f"context recall {float(metrics.get('context_recall') or 0):.3f}, correctness {float(metrics.get('answer_correctness') or 0):.3f}."
        )
    if task == "generate" and metrics.get("rubric_mean") is not None:
        win = (
            f"; win rate against the reference {float(metrics['win_rate']):.3f}"
            if metrics.get("win_rate") is not None
            else ""
        )
        return f"Mean rubric score {float(metrics['rubric_mean']):.3f}{ci}{win}; {passed} of {n} passed."
    if task == "expert" and metrics.get("accuracy") is not None:
        domains = metrics.get("by_slice") or []
        weakest = min(domains, key=lambda item: item.get("value") or 0) if domains else None
        tail = (
            f"; weakest domain {weakest['name']} ({_pct(float(weakest['value']))}%)"
            if weakest and len(domains) > 1
            else ""
        )
        correct = sum(1 for case in cases if case.get("exact"))
        return f"{correct} of {n} correct ({_pct(float(metrics['accuracy']))}%){ci}{tail}."
    if metrics.get("judge_score_mean") is not None:
        return f"Judge score averaged {float(metrics['judge_score_mean']):.3f}{ci}; {passed} of {n} passed the judge."
    if task == "extract":
        exact = sum(1 for case in cases if case.get("exact"))
        return f"Mean token F1 {float(metrics.get('mean_f1') or 0):.3f}{ci}; {exact} of {n} spans matched exactly."
    if task == "probability":
        return (
            f"1 − Brier {float(metrics.get('one_minus_brier') or 0):.3f}{ci}; mean absolute error "
            f"{float(metrics.get('mean_abs_error') or 0):.3f}; {passed} of {n} within 0.10."
        )
    if task == "decide":
        return f"{passed} of {n} episodes cleared their campaign; mean return {float(metrics.get('mean_return') or 0):.2f}."
    if task == "instruct":
        return f"{passed} of {n} met every instruction{ci}; instruction accuracy {float(metrics.get('instruction_accuracy') or 0):.3f}."
    if task == "toolcall":
        return f"{passed} of {n} tool calls correct{ci}; name accuracy {float(metrics.get('name_accuracy') or 0):.3f}."
    if task == "summarize":
        return f"Mean token overlap (rouge1) {float(metrics.get('rouge1') or metrics.get('mean_f1') or 0):.3f}{ci}; {passed} of {n} passed."
    shown = f"{value:.3f}" if value is not None else "n/a"
    return f"{primary} {shown}{ci}; {passed} of {n} passed."


def _case_score(case: dict[str, Any]) -> float:
    for key in ("judge_score", "f1"):
        value = _number(case.get(key))
        if value is not None:
            return value
    return 0.0


def _quality(
    task: str,
    metrics: dict[str, Any],
    cases: list[dict[str, Any]],
    lift: dict[str, float | None],
) -> dict[str, Any]:
    interval = metrics.get("interval") if isinstance(metrics.get("interval"), dict) else {}
    low, high = _number(interval.get("low")), _number(interval.get("high"))
    gates = ((metrics.get("kpi") or {}).get("gates") or []) if isinstance(metrics.get("kpi"), dict) else []
    confusion = metrics.get("confusion") if isinstance(metrics.get("confusion"), list) else []
    off = [item for item in confusion if item.get("gold") != item.get("predicted")]
    per_class = metrics.get("per_class") if isinstance(metrics.get("per_class"), list) else []
    reasons = Counter(reason for case in cases if (reason := fail_reason(case, task)))
    misses = [case for case in cases if not case.get("ok")]
    misses.sort(key=lambda case: (_case_score(case), -len(str(case.get("prompt") or ""))))
    return {
        "summary": quality_summary(task, metrics, cases),
        "primary": {
            "name": metrics.get("primary"),
            "value": _number(metrics.get("primary_value")),
            "ci": [low, high] if low is not None and high is not None else None,
        },
        "gates": [
            {key: gate.get(key) for key in ("name", "ok", "actual", "threshold", "comparator", "description")}
            for gate in gates
        ],
        "lift": lift,
        "confusions": [
            {"gold": item.get("gold"), "pred": item.get("predicted"), "n": item.get("n")}
            for item in sorted(off, key=lambda item: -int(item.get("n") or 0))[:TOP_N]
        ],
        "by_class": [
            {key: item.get(key) for key in ("label", "support", "precision", "recall", "f1")}
            for item in sorted(
                per_class, key=lambda item: (float(item.get("f1") or 0), -int(item.get("support") or 0))
            )
        ],
        "miss_reasons": [{"name": name, "n": reasons[name]} for name in FAIL_ORDER if reasons[name]],
        "worst_cases": [
            {
                "id": case.get("id"),
                "prompt": _clip(case.get("prompt")),
                "reference": case.get("reference"),
                "prediction": case.get("prediction"),
                "reason": fail_reason(case, task),
            }
            for case in misses[:TOP_N]
        ],
    }


def _model(meta: dict[str, Any], root: Path | None) -> dict[str, Any]:
    model_id = str(meta.get("model_id") or "")
    try:
        card = model_by_id(model_id, lab_root=root)
    except KeyError:
        card = {"id": model_id, "name": model_id, "engine": meta.get("engine")}
    return {
        "id": model_id,
        "name": card.get("name"),
        "engine": meta.get("engine") or card.get("engine"),
        "reasoning": bool(card.get("reasoning")),
        "params_b": card.get("params_b"),
        "served_name": card.get("served_name"),
        "revision": meta.get("model_revision"),
        "image": meta.get("vllm_image"),
    }


def _prompt(meta: dict[str, Any]) -> dict[str, Any] | None:
    prompt_id = meta.get("prompt_id")
    if not prompt_id:
        return None
    try:
        card = get_prompt(str(prompt_id))
    except (FileNotFoundError, ValueError):
        return None
    out = {key: card[key] for key in ("id", "task", "system", "user")}
    if meta.get("prompt_sha") and card.get("prompt_sha") != meta.get("prompt_sha"):
        out["changed_since_run"] = True
    return out


def _scorer(library_id: str | None) -> dict[str, Any] | None:
    if not library_id:
        return None
    try:
        library = get_library(library_id)
    except ValueError:
        return {"id": library_id, "name": library_id, "description": "", "primary": None, "definitions": {}}
    return {key: library.get(key) for key in ("id", "name", "description", "primary")} | {
        "definitions": library.get("definitions") or {}
    }


def _lift(run_id: str, root: Path | None) -> dict[str, float | None]:
    try:
        report = build_report(run_id, root)
    except (FileNotFoundError, ValueError):
        return {"over_floor": None, "gap_to_ceiling": None}
    baseline, oracle = report.get("baseline") or {}, report.get("oracle") or {}
    return {"over_floor": _number(baseline.get("lift")), "gap_to_ceiling": _number(oracle.get("gap"))}


def run_details(run_id: str, root: Path | None = None) -> dict[str, Any]:
    """The ``GET /api/runs/{id}/details`` body. Fields older runs never stored come back null."""
    loaded = load_run(run_id, root)
    meta, path = loaded["meta"], loaded["path"]
    metrics = _read(path / "metrics.json")
    profile = _read(path / "profile.json")
    cases = load_cases(path)
    stored = meta.get("generation") if isinstance(meta.get("generation"), dict) else {}
    generation = {key: value for key, value in stored.items() if key != "system_prompt"}
    endpoint = meta.get("runner") == "endpoint"
    concurrency = int(profile.get("concurrency") or generation.get("concurrency") or 1) if endpoint else None
    if endpoint:
        generation["concurrency"] = concurrency
    model = _model(meta, root)
    task = str(meta.get("task") or metrics.get("task") or "")
    timing = _timing(cases, meta=meta, profile=profile, concurrency=concurrency)
    mean_power = _number(profile.get("mean_power_w"))
    thinking = _thinking_on(generation, model["reasoning"]) if endpoint else False
    timing["diagnosis"] = diagnose(
        timing,
        cases=cases,
        generation=generation if endpoint else {},
        reasoning=model["reasoning"],
        mean_power_w=mean_power,
        no_thinking_tokens=_no_thinking_mean(meta, root) if thinking else None,
    )
    return {
        "run_id": run_id,
        "settings": {
            "model": model,
            "generation": generation,
            "system_prompt": str(stored.get("system_prompt") or ""),
            "prompt": _prompt(meta),
            "request_example": profile.get("request_example"),
            "scorer": _scorer(meta.get("library_id")),
            "dataset": {
                "id": meta.get("dataset_id"),
                "task": task,
                "split": meta.get("split"),
                "rows": len(cases) or metrics.get("n"),
                "sha256": meta.get("dataset_sha256"),
            },
        },
        "timing": timing,
        "energy": {
            "energy_j": _number(profile.get("energy_j", meta.get("energy_j"))),
            "mean_power_w": mean_power,
            "peak_mem_gb": _number(profile.get("peak_mem_gb", meta.get("peak_mem_gb"))),
            "j_per_1k_tokens": _number(profile.get("j_per_1k_tokens", meta.get("j_per_1k_tokens"))),
            "power_timeline": profile.get("power_timeline"),
        },
        "quality": _quality(task, metrics, cases, _lift(run_id, root)),
    }
