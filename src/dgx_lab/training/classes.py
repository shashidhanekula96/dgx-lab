"""Per-class report for a tuned run: precision, recall and F1 per label for tuned and base, and what the tuned model confuses."""

from __future__ import annotations

from collections import Counter
from typing import Any

from dgx_lab.scoring import _norm

CLASS_TASKS = {"categorize", "route"}
TOP_CONFUSED = 10


def _pairs(cases: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """``(gold, predicted)`` per scored row. Rows without a gold label are skipped; an unreadable answer is ``""``."""
    out = []
    for case in cases:
        gold = str(case.get("gold_label") or _norm(str(case.get("reference") or "")))
        if gold:
            out.append((gold, str(case.get("pred_label") or _norm(str(case.get("prediction") or "")))))
    return out


def class_report(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """``{n, accuracy, macro_f1, labels[{label, support, precision, recall, f1}], confused[{true, predicted, count}]}``.

    Labels are the gold labels seen, worst F1 first. ``confused`` is the top wrong (true, predicted) pairs, most frequent first.
    """
    pairs = _pairs(cases)
    gold_n = Counter(gold for gold, _ in pairs)
    pred_n = Counter(pred for _, pred in pairs)
    right = Counter(gold for gold, pred in pairs if gold == pred)
    labels = []
    for label, support in gold_n.items():
        tp = right[label]
        precision = tp / pred_n[label] if pred_n[label] else 0.0
        recall = tp / support
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        labels.append(
            {"label": label, "support": support, "precision": precision, "recall": recall, "f1": f1}
        )
    labels.sort(key=lambda item: (item["f1"], -item["support"], item["label"]))
    wrong = Counter((gold, pred) for gold, pred in pairs if gold != pred)
    confused = [
        {"true": gold, "predicted": pred, "count": count}
        for (gold, pred), count in sorted(wrong.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_CONFUSED]
    ]
    return {
        "n": len(pairs),
        "accuracy": sum(right.values()) / len(pairs) if pairs else 0.0,
        "macro_f1": sum(item["f1"] for item in labels) / len(labels) if labels else 0.0,
        "labels": labels,
        "confused": confused,
    }


def compare_classes(tuned_cases: list[dict[str, Any]], base_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Both reports, the tuned model's confused pairs, and every label ordered worst-first by the tuned F1."""
    tuned, base = class_report(tuned_cases), class_report(base_cases)
    order = [item["label"] for item in tuned["labels"]]
    order += sorted({item["label"] for item in base["labels"]} - set(order))
    return {
        "tuned": {key: tuned[key] for key in ("n", "accuracy", "macro_f1", "labels")},
        "base": {key: base[key] for key in ("n", "accuracy", "macro_f1", "labels")},
        "confused": tuned["confused"],
        "worst_first": order,
    }
