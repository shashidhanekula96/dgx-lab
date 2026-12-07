# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Deterministic case scores and aggregates. Quality numbers are functions of the case log."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from typing import Any

BOOTSTRAP_SEED = 0
BOOTSTRAP_SAMPLES = 1000
SUMMARY_F1_BAR = 0.35


def token_f1(prediction: str, reference: str) -> float:
    pred = prediction.lower().split()
    ref = reference.lower().split()
    if not pred or not ref:
        return 0.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").split())


def _parse_prob(text: str) -> float | None:
    token = _norm(text).split(" ", 1)[0] if _norm(text) else ""
    if not token:
        return None
    try:
        value = float(token)
    except ValueError:
        return None
    if value < 0.0 or value > 1.0:
        return None
    return value


def case_prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    if messages and isinstance(messages[0], dict):
        return str(messages[0].get("content") or "")
    return str(row.get("prompt") or "")


def score_pair(task: str, prediction: str, reference: str) -> dict[str, Any]:
    pred_n = _norm(prediction)
    ref_n = _norm(reference)
    if task in {"categorize", "route"}:
        exact = pred_n == ref_n and bool(ref_n)
        f1 = 1.0 if exact else 0.0
        format_ok = bool(pred_n)
        success = exact
        extra = {"gold_label": ref_n, "pred_label": pred_n}
    elif task == "probability":
        pred_p = _parse_prob(prediction)
        ref_p = _parse_prob(reference)
        exact = pred_p is not None and ref_p is not None and round(pred_p, 3) == round(ref_p, 3)
        if pred_p is None or ref_p is None:
            abs_error = 1.0
            brier = 1.0
        else:
            abs_error = abs(pred_p - ref_p)
            brier = abs_error * abs_error
        f1 = max(0.0, 1.0 - abs_error)
        format_ok = pred_p is not None
        success = format_ok and abs_error <= 0.10
        extra = {"brier": brier, "abs_error": abs_error}
    elif task == "extract":
        exact_equal = pred_n == ref_n and bool(ref_n)
        contained = bool(ref_n) and ref_n in pred_n
        exact = exact_equal or contained
        f1 = 1.0 if exact else token_f1(prediction, reference)
        format_ok = bool(pred_n)
        success = exact
        extra = {}
    else:
        f1 = token_f1(prediction, reference)
        exact = pred_n == ref_n and bool(ref_n)
        format_ok = bool(pred_n)
        success = f1 >= SUMMARY_F1_BAR
        extra = {"rouge1": token_f1(prediction, reference)}
    return {
        "ok": success,
        "exact": exact,
        "f1": f1,
        "format_ok": format_ok,
        **extra,
    }


def _check_ok(check: dict[str, Any], prediction: str) -> bool:
    kind = str(check.get("type") or "")
    text = prediction.strip()
    if kind == "json_object":
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return False
        return isinstance(value, dict)
    if kind == "max_words":
        return len(text.split()) <= int(check["n"])
    if kind == "contains":
        return str(check.get("text") or "").lower() in text.lower()
    if kind == "ends_with":
        return text.endswith(str(check.get("text") or ""))
    raise ValueError(f"Unknown instruction check: {kind}")


def score_instruct(prediction: str, reference: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    """IFEval-style strict prompt accuracy: every listed check must hold."""
    flags = [_check_ok(check, prediction) for check in checks]
    total = len(flags)
    passed = sum(1 for flag in flags if flag)
    accuracy = passed / total if total else 0.0
    pred_n = _norm(prediction)
    ref_n = _norm(reference)
    return {
        "ok": bool(flags) and all(flags),
        "exact": pred_n == ref_n and bool(ref_n),
        "f1": accuracy,
        "format_ok": bool(pred_n),
        "instruction_accuracy": accuracy,
        "checks_passed": passed,
        "checks_total": total,
    }


_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\((.*)\)", re.DOTALL)


def _norm_args(arguments: dict[str, Any]) -> dict[str, str]:
    return {_norm(str(key)): _norm(str(value)) for key, value in arguments.items()}


def _parse_call(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    obj: Any = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                obj = None
    if isinstance(obj, dict) and obj.get("name"):
        arguments = obj.get("arguments") or {}
        if not isinstance(arguments, dict):
            return None
        return {"name": str(obj["name"]), "arguments": arguments}
    match = _CALL_RE.search(raw)
    if not match:
        return None
    arguments: dict[str, str] = {}
    body = match.group(2).strip()
    if body:
        for part in body.split(","):
            if "=" not in part:
                return None
            key, value = part.split("=", 1)
            arguments[key.strip()] = value.strip().strip("\"'")
    return {"name": match.group(1), "arguments": arguments}


def _as_call(obj: Any) -> dict[str, Any] | None:
    """``{"name", "arguments"}`` or an OpenAI ``{"function": {...}}`` call; arguments may be a JSON string."""
    if isinstance(obj, dict) and isinstance(obj.get("function"), dict):
        obj = obj["function"]
    if not isinstance(obj, dict) or not obj.get("name"):
        return None
    arguments = obj.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return {"name": str(obj["name"]), "arguments": arguments}


def parse_calls(text: str) -> list[dict[str, Any]] | None:
    """Every call in a reply: a JSON list, one JSON call, or ``fn(a=b)``. ``[]`` is an explicit no-call; None is unreadable."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]")
        obj = None
        if start >= 0 and end > start:
            try:
                obj = json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                obj = None
    if isinstance(obj, list):
        calls = [_as_call(item) for item in obj]
        return None if any(call is None for call in calls) else calls  # type: ignore[return-value]
    one = _as_call(obj) if obj is not None else _parse_call(raw)
    return [one] if one is not None else None


def _gold_calls(reference: str) -> list[dict[str, Any]]:
    try:
        gold = json.loads(reference)
    except json.JSONDecodeError as exc:
        raise ValueError("tool reference is not JSON") from exc
    items = gold if isinstance(gold, list) else [gold]
    calls = [_as_call(item) for item in items]
    if any(call is None for call in calls):
        raise ValueError("tool reference needs a name and object arguments for every call")
    return calls  # type: ignore[return-value]


def _tool_params(tools: list[dict[str, Any]] | None) -> dict[str, tuple[list[str], set[str]]]:
    """Per function name: (required argument names, every declared argument name)."""
    out: dict[str, tuple[list[str], set[str]]] = {}
    for tool in tools or []:
        spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if isinstance(spec, dict) and spec.get("name"):
            parameters = spec.get("parameters") or {}
            required = [str(key) for key in parameters.get("required") or []]
            out[_norm(str(spec["name"]))] = (
                required,
                {str(key) for key in (parameters.get("properties") or {})} | set(required),
            )
    return out


def _args_match(got: dict[str, Any], want: dict[str, Any], declared: set[str] | None) -> bool:
    """Every expected argument has its value. Extra arguments pass only when the schema declares them optional,
    so filling in an optional ``unit`` is fine and inventing an undeclared argument is not."""
    got_n, want_n = _norm_args(got), _norm_args(want)
    if any(got_n.get(key) != value for key, value in want_n.items()):
        return False
    extra = {key for key in got_n if key not in want_n}
    if not extra:
        return True
    allowed = {_norm(name) for name in declared or set()}
    return extra <= allowed


def score_tool(prediction: str, reference: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """BFCL-style match over every expected call: names and arguments, order-free, types coerced.

    ``reference`` is one call or a list of calls; ``[]`` means the model should not call anything.
    """
    gold = _gold_calls(reference)
    parsed = parse_calls(prediction)
    abstain = not gold
    format_ok = parsed is not None or abstain
    predicted = parsed or []
    remaining = list(predicted)
    matched = 0
    arg_scores: list[float] = []
    params = _tool_params(tools)
    for want in gold:
        same_name = [call for call in remaining if _norm(call["name"]) == _norm(want["name"])]
        declared = params.get(_norm(want["name"]), ([], set()))[1]
        exact = next(
            (call for call in same_name if _args_match(call["arguments"], want["arguments"], declared)), None
        )
        if exact is not None:
            matched += 1
            arg_scores.append(1.0)
            remaining.remove(exact)
        elif same_name:
            got, wanted = _norm_args(same_name[0]["arguments"]), _norm_args(want["arguments"])
            arg_scores.append(
                sum(1 for key, value in wanted.items() if got.get(key) == value) / len(wanted)
                if wanted
                else 0.0
            )
            remaining.remove(same_name[0])
    names_gold = Counter(_norm(call["name"]) for call in gold)
    names_pred = Counter(_norm(call["name"]) for call in predicted)
    widest = max(len(gold), len(predicted))
    missing = sum(
        1
        for call in predicted
        for key in params.get(_norm(call["name"]), ([], set()))[0]
        if key not in call["arguments"]
    )
    exact = matched == len(gold) and len(predicted) == len(gold)
    return {
        "ok": exact,
        "exact": exact,
        "f1": 1.0 if widest == 0 else 2 * matched / (len(gold) + len(predicted)),
        "format_ok": format_ok,
        "name_accuracy": 1.0 if widest == 0 else sum((names_gold & names_pred).values()) / widest,
        "arg_accuracy": 1.0 if not gold else sum(arg_scores) / len(gold),
        "calls_expected": len(gold),
        "calls_made": len(predicted),
        # The calls as the scorer read them, so the case view shows exactly what was matched.
        "calls": predicted,
        "reply_readable": parsed is not None,
        "missing_required": missing,
        "abstain_expected": abstain,
    }


_LETTER = re.compile(r"(?:answer|option|choice)?\s*[:\-]?\s*\(?\b([A-J])\b\)?", re.IGNORECASE)


def mcq_letter(prediction: str) -> str | None:
    """The chosen option letter: a bare letter, ``(B)``, ``Answer: C``. The first one stated wins."""
    text = _THINK_RE.sub("", prediction or "").strip()
    labelled = re.search(r"\b(?:answer|option|choice)\s*(?:is)?\s*[:\-]?\s*\(?([A-J])\b", text, re.IGNORECASE)
    if labelled:
        return labelled.group(1).upper()
    match = _LETTER.match(text)
    return match.group(1).upper() if match else None


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def score_expert(prediction: str, row: dict[str, Any]) -> dict[str, Any]:
    """Multiple choice when the row lists choices (letter match), otherwise a short free-form answer."""
    reference = str(row.get("reference") or "")
    if (row.get("fields") or {}).get("choices"):
        letter = mcq_letter(prediction)
        exact = letter is not None and letter == reference.strip().upper()[:1]
        return {
            "ok": exact,
            "exact": exact,
            "f1": 1.0 if exact else 0.0,
            "format_ok": letter is not None,
            "pred_label": letter or "",
            "gold_label": reference.strip().upper()[:1],
        }
    return score_pair("extract", prediction, reference)


def score_case(task: str, prediction: str, row: dict[str, Any]) -> dict[str, Any]:
    reference = str(row.get("reference") or "")
    if task == "instruct":
        checks = row.get("checks") or []
        if not isinstance(checks, list):
            raise ValueError("instruct checks must be a list")
        return score_instruct(prediction, reference, checks)
    if task == "toolcall":
        return score_tool(prediction, reference, row.get("tools"))
    if task == "expert":
        return score_expert(prediction, row)
    if task == "generate":
        checks = row.get("checks") or []
        if checks:
            return score_instruct(prediction, reference, checks)
        pred_n = _norm(prediction)
        return {
            "ok": bool(pred_n),
            "exact": False,
            "f1": token_f1(prediction, reference) if reference else 0.0,
            "format_ok": bool(pred_n),
        }
    if task == "rag":
        # A deterministic floor; the judge adds faithfulness, relevancy and the context scores.
        return score_pair("summarize", prediction, reference)
    return score_pair(task, prediction, reference)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _primary_values(cases: list[dict[str, Any]], primary: str) -> list[float]:
    if primary == "accuracy":
        return [1.0 if case.get("exact") else 0.0 for case in cases]
    if primary == "rouge1":
        return [float(case.get("rouge1") or 0.0) for case in cases]
    if primary == "mean_f1":
        return [float(case.get("f1") or 0.0) for case in cases]
    if primary == "success_rate":
        return [1.0 if case.get("ok") else 0.0 for case in cases]
    if primary == "exact_match":
        return [1.0 if case.get("exact") else 0.0 for case in cases]
    if primary == "one_minus_brier":
        return [1.0 - float(case.get("brier") or 0.0) for case in cases]
    if primary == "judge_score_mean":
        return [float(case.get("judge_score") or 0.0) for case in cases]
    if primary == "call_f1":
        return [float(case.get("f1") or 0.0) for case in cases]
    if primary == "win_rate":
        return [float(case.get("pairwise") or 0.0) for case in cases]
    if primary in CASE_MEANS:
        return [float(case.get(CASE_MEANS[primary]) or 0.0) for case in cases]
    raise ValueError(f"Unsupported primary metric: {primary}")


# Run metric -> the case field it averages. Judge-scored fields are absent until the judge pass runs.
CASE_MEANS = {
    "arg_accuracy": "arg_accuracy",
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "context_precision": "context_precision",
    "context_recall": "context_recall",
    "answer_correctness": "answer_correctness",
    "rubric_mean": "rubric_score",
}


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if sorted_vals[0] == sorted_vals[-1]:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def bootstrap_interval(
    cases: list[dict[str, Any]],
    primary: str,
    *,
    seed: int = BOOTSTRAP_SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    if not cases:
        return {"metric": primary, "low": 0.0, "high": 0.0, "seed": seed, "samples": 0}
    rng = random.Random(seed)
    n = len(cases)
    base = _primary_values(cases, primary)
    stats: list[float] = []
    for _ in range(samples):
        stats.append(_mean([base[rng.randrange(n)] for _ in range(n)]))
    stats.sort()
    return {
        "metric": primary,
        "low": _percentile(stats, 0.025),
        "high": _percentile(stats, 0.975),
        "seed": seed,
        "samples": samples,
    }


def length_slices(cases: list[dict[str, Any]], primary: str) -> list[dict[str, Any]]:
    ranked = sorted(cases, key=lambda case: (len(str(case.get("prompt") or "")), str(case.get("id") or "")))
    buckets: dict[str, list[dict[str, Any]]] = {"short": [], "mid": [], "long": []}
    n = len(ranked)
    if n == 1:
        buckets["short"] = ranked
    elif n == 2:
        buckets["short"] = [ranked[0]]
        buckets["long"] = [ranked[1]]
    else:
        names = ("short", "mid", "long")
        for index, case in enumerate(ranked):
            buckets[names[min(2, (index * 3) // n)]].append(case)
    out: list[dict[str, Any]] = []
    for name in ("short", "mid", "long"):
        group = buckets[name]
        if not group:
            continue
        out.append(
            {
                "name": name,
                "n": len(group),
                "primary": primary,
                "value": _mean(_primary_values(group, primary)),
            }
        )
    return out


def _classification(cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    pairs: list[tuple[str, str]] = []
    for case in cases:
        gold = str(case.get("gold_label") or _norm(str(case.get("reference") or "")))
        pred = str(case.get("pred_label") or _norm(str(case.get("prediction") or "")))
        pairs.append((gold, pred))
    counts = Counter(pairs)
    confusion = [{"gold": gold, "predicted": pred, "n": n} for (gold, pred), n in sorted(counts.items())]
    gold_labels = sorted({gold for gold, _ in pairs if gold})
    per_class: list[dict[str, Any]] = []
    f1s: list[float] = []
    for label in gold_labels:
        tp = sum(1 for gold, pred in pairs if gold == label and pred == label)
        fp = sum(1 for gold, pred in pairs if gold != label and pred == label)
        fn = sum(1 for gold, pred in pairs if gold == label and pred != label)
        support = sum(1 for gold, _ in pairs if gold == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
        f1s.append(f1)
    macro = _mean(f1s)
    return confusion, per_class, macro


def aggregate_metrics(
    cases: list[dict[str, Any]], library: dict[str, Any], *, pending: bool = False
) -> dict[str, Any]:
    """Write every quality number from the case rows and the declared pack.

    ``pending`` is a run whose judge pass has not run yet: a judge-scored primary is left unset, not an error.
    """
    if not cases:
        raise ValueError("no cases")
    n = len(cases)
    primary = str(library["primary"])
    declared = set(library.get("metrics") or [])
    metrics: dict[str, Any] = {
        "n": n,
        "library_id": library["id"],
        "scorer_id": library["scorer_id"],
        "primary": primary,
        "success_rate": sum(1 for case in cases if case["ok"]) / n,
        "exact_match": sum(1 for case in cases if case["exact"]) / n,
        "mean_f1": sum(float(case["f1"]) for case in cases) / n,
        "format_validity_rate": sum(1 for case in cases if case["format_ok"]) / n,
        "mean_latency_ms": sum(float(case["latency_ms"]) for case in cases) / n,
        "p95_latency_ms": _percentile(sorted(float(case["latency_ms"]) for case in cases), 0.95),
        "max_latency_ms": max(float(case["latency_ms"]) for case in cases),
        "seed": BOOTSTRAP_SEED,
    }
    if "accuracy" in declared:
        metrics["accuracy"] = metrics["exact_match"]
    if "macro_f1" in declared:
        confusion, per_class, macro = _classification(cases)
        metrics["macro_f1"] = macro
        metrics["per_class"] = per_class
        metrics["confusion"] = confusion
    if "rouge1" in declared:
        metrics["rouge1"] = _mean([float(case.get("rouge1") or 0.0) for case in cases])
    if "one_minus_brier" in declared or "brier" in declared:
        briers = [float(case.get("brier") or 0.0) for case in cases]
        metrics["brier"] = _mean(briers)
        metrics["one_minus_brier"] = 1.0 - metrics["brier"]
        metrics["mean_abs_error"] = _mean([float(case.get("abs_error") or 0.0) for case in cases])
    if any(case.get("judge_score") is not None for case in cases):
        metrics["judge_score_mean"] = _mean([float(case.get("judge_score") or 0.0) for case in cases])
        metrics["judge_pass_rate"] = sum(1 for case in cases if case.get("judge_ok")) / n
        metrics["judge_format_rate"] = sum(1 for case in cases if case.get("judge_format_ok")) / n
    if "mean_return" in declared:
        metrics["mean_return"] = _mean([float(case.get("episode_return") or 0.0) for case in cases])
    if "crash_rate" in declared:
        metrics["crash_rate"] = sum(1 for case in cases if case.get("crashed")) / n
    if "invalid_action_rate" in declared or "legal_action_rate" in declared:
        rates: list[float] = []
        for case in cases:
            steps = int(case.get("steps") or 0)
            invalid = int(case.get("invalid_actions") or 0)
            rates.append(invalid / steps if steps else 0.0)
        invalid_rate = _mean(rates)
        if "invalid_action_rate" in declared:
            metrics["invalid_action_rate"] = invalid_rate
        if "legal_action_rate" in declared:
            metrics["legal_action_rate"] = 1.0 - invalid_rate
    if "mean_steps" in declared:
        metrics["mean_steps"] = _mean([float(case.get("steps") or 0.0) for case in cases])
    if "mean_survival_steps" in declared:
        metrics["mean_survival_steps"] = _mean(
            [float(case.get("survival_steps") or case.get("steps") or 0.0) for case in cases]
        )
    if "mean_levels_cleared" in declared:
        metrics["mean_levels_cleared"] = _mean([float(case.get("levels_cleared") or 0.0) for case in cases])
    if "mean_score" in declared:
        metrics["mean_score"] = _mean([float(case.get("score") or 0.0) for case in cases])
    if (
        "mean_decision_latency_ms" in declared
        or "p50_decision_latency_ms" in declared
        or "p95_decision_latency_ms" in declared
    ):
        samples = [float(sample) for case in cases for sample in (case.get("decision_latencies") or [])]
        ordered = sorted(samples)
        metrics["mean_decision_latency_ms"] = _mean(samples)
        metrics["p50_decision_latency_ms"] = _percentile(ordered, 0.50) if samples else 0.0
        metrics["p95_decision_latency_ms"] = _percentile(ordered, 0.95) if samples else 0.0
    if "mean_time_to_first_action_ms" in declared:
        firsts = [
            float((case.get("decision_latencies") or [0.0])[0]) if case.get("decision_latencies") else 0.0
            for case in cases
        ]
        metrics["mean_time_to_first_action_ms"] = _mean(firsts)
    if "mean_steps_per_second" in declared:
        throughputs: list[float] = []
        for case in cases:
            survival = float(case.get("survival_steps") or case.get("steps") or 0.0)
            seconds = float(case.get("latency_ms") or 0.0) / 1000.0
            throughputs.append(survival / seconds if seconds > 0 else 0.0)
        metrics["mean_steps_per_second"] = _mean(throughputs)
    if "instruction_accuracy" in declared:
        metrics["instruction_accuracy"] = _mean(
            [float(case.get("instruction_accuracy") or 0.0) for case in cases]
        )
    if "name_accuracy" in declared:
        metrics["name_accuracy"] = _mean([float(case.get("name_accuracy") or 0.0) for case in cases])
    token_rows = [case for case in cases if case.get("completion_tokens") is not None]
    if token_rows:
        seconds = sum(float(case["latency_ms"]) for case in token_rows) / 1000.0
        tokens = sum(int(case["completion_tokens"]) for case in token_rows)
        if seconds > 0:
            metrics["tokens_per_second"] = tokens / seconds
    for metric, field in CASE_MEANS.items():
        if metric in declared and any(case.get(field) is not None for case in cases):
            metrics[metric] = _mean([float(case.get(field) or 0.0) for case in cases])
    if "call_exact" in declared:
        metrics["call_exact"] = metrics["exact_match"]
    if "call_f1" in declared:
        metrics["call_f1"] = metrics["mean_f1"]
    if "irrelevance_accuracy" in declared:
        abstain = [case for case in cases if case.get("abstain_expected")]
        if abstain:
            metrics["irrelevance_accuracy"] = sum(1 for case in abstain if case.get("ok")) / len(abstain)
    if "checks_pass_rate" in declared:
        checked = [case for case in cases if int(case.get("checks_total") or 0) > 0]
        if checked:
            metrics["checks_pass_rate"] = sum(1 for case in checked if case.get("ok")) / len(checked)
    if "win_rate" in declared and any(case.get("pairwise") is not None for case in cases):
        metrics["win_rate"] = _mean([float(case.get("pairwise") or 0.0) for case in cases])
    criteria = [
        case.get("criteria_scores") for case in cases if isinstance(case.get("criteria_scores"), dict)
    ]
    if criteria:
        names = sorted({name for scores in criteria for name in scores})
        metrics["criteria"] = {
            name: _mean([float(scores.get(name) or 0.0) for scores in criteria]) for name in names
        }
    if primary not in metrics:
        if pending:
            metrics["primary_value"] = None
            metrics["slices"] = []
            metrics["pending_judge"] = True
            return metrics
        raise ValueError(f"library {library['id']} primary {primary} was not computed")
    metrics["primary_value"] = float(metrics[primary])
    metrics["slices"] = length_slices(cases, primary)
    metrics["interval"] = bootstrap_interval(cases, primary)
    if library.get("slice_by"):
        metrics["by_slice"] = field_slices(cases, primary)
    return metrics


def field_slices(cases: list[dict[str, Any]], primary: str) -> list[dict[str, Any]]:
    """Primary score per value of the library's ``slice_by`` field (domain, tool category), largest first."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(str(case.get("slice") or "unlabelled"), []).append(case)
    out = [
        {"name": name, "n": len(group), "primary": primary, "value": _mean(_primary_values(group, primary))}
        for name, group in groups.items()
    ]
    return sorted(out, key=lambda item: (-item["n"], item["name"]))
