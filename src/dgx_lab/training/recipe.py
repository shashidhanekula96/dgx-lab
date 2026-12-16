"""The data recipe: fixes applied to training rows before validation is carved out, and the issue finder behind
``POST /api/training/data/issues``. Order and settings are in docs/reference/schemas.md ("Training, round 2").

Every fix reports a step ``{fix, setting, removed, added, examples}``. Anything that samples is seeded, so the same
config always gives the same rows.
"""

from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from dgx_lab.checks import prompt_key
from dgx_lab.training.config import LIMITS, RECIPE_DEFAULTS
from dgx_lab.training.data import (
    CLOSED_TASKS,
    _build,
    class_counts,
    dataset_task,
    load_sources,
    row_label,
    row_prompt,
    split_keys,
)

CHARS_PER_TOKEN = 4  # the length estimate: characters / 4
MAX_EXAMPLES = 5
EXAMPLE_PROMPT_CHARS = 400
EXAMPLE_LABEL_CHARS = 120
DUPLICATE_SHARE = 0.01  # recommend keeping one copy from this share of duplicate rows up
NEAR_EXTRA_SHARE = (
    0.02  # recommend near-duplicate grouping when it removes this share of rows more than exact
)
BALANCE_CAP_MAX_LOSS = 0.3  # recommend capping classes only when it keeps at least 70% of the rows
BALANCE_REPORT_RATIO = 2.0  # largest:smallest class at which imbalance is reported
BALANCE_FIX_RATIO = 3.0  # ... and from which capping at 3x is recommended
TOO_LONG_SHARE = 0.05  # recommend dropping long rows above this share
VALIDATION_ROWS = 200  # validation smaller than this is noisy
VALIDATION_MAX_SHARE = (
    0.15  # never recommend holding back more than this: a tiny dataset needs its rows to learn from
)
VALIDATION_TINY = 50  # ... and this small is a warning
LEAK_WARN_SHARE = 0.01  # share of test+gold rows seen in training that is a warning rather than information
VAL_CLASSES_NAMED = 3  # labels named in the "missing from validation" title

_PLACEHOLDER = re.compile(r"\{\{[^{}]*\}\}")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
_LINE_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")

Row = dict[str, Any]


_cached_prompt_key = lru_cache(maxsize=1 << 17)(
    prompt_key
)  # find_issues hashes the same prompts once per fix


def _key(row: Row) -> str:
    return _cached_prompt_key(row_prompt(row))


@lru_cache(maxsize=400_000)
def near_key(text: str) -> str:
    """Lowercase, whitespace collapsed, digit runs and ``{{placeholders}}`` masked: rows that differ only there match."""
    text = _PLACEHOLDER.sub("{{}}", text.lower())
    return _SPACES.sub(" ", _DIGITS.sub("0", text)).strip()


def tidy_text(text: str) -> str:
    """Spaces and tabs collapsed, lines trimmed, at most one blank line in a row, ends stripped."""
    lines = [_LINE_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _tidy_row(row: Row) -> Row:
    out = dict(row)
    if isinstance(row.get("messages"), list):
        out["messages"] = [
            {**m, "content": tidy_text(m["content"])}
            if isinstance(m, dict) and isinstance(m.get("content"), str)
            else m
            for m in row["messages"]
        ]
    for key in ("prompt", "reference"):
        if isinstance(row.get(key), str):
            out[key] = tidy_text(row[key])
    return out


def row_chars(row: Row) -> int:
    """Characters of everything the model reads or writes for this row."""
    messages = row.get("messages") or []
    text = (
        sum(len(str(m.get("content") or "")) for m in messages if isinstance(m, dict))
        if messages
        else len(row_prompt(row))
    )
    return text + len(row_label(row))


def example(row: Row) -> dict[str, str]:
    return {"prompt": row_prompt(row)[:EXAMPLE_PROMPT_CHARS], "label": row_label(row)[:EXAMPLE_LABEL_CHARS]}


def _step(fix: str, setting: Any, removed: list[Row], added: list[Row] | None = None) -> dict[str, Any]:
    added = added or []
    return {
        "fix": fix,
        "setting": setting,
        "removed": len(removed),
        "added": len(added),
        "examples": [example(row) for row in (removed or added)[:MAX_EXAMPLES]],
    }


def _split(rows: list[Row], keep: Any) -> tuple[list[Row], list[Row]]:
    kept: list[Row] = []
    dropped: list[Row] = []
    for row in rows:
        (kept if keep(row) else dropped).append(row)
    return kept, dropped


def _keep_copies(rows: list[Row], key: Any, copies: int) -> tuple[list[Row], list[Row]]:
    """The first ``copies`` rows of each ``key`` in order; the rest are dropped."""
    seen: Counter[Any] = Counter()

    def keep(row: Row) -> bool:
        k = key(row)
        seen[k] += 1
        return seen[k] <= copies

    return _split(rows, keep)


def _resolve_conflicts(rows: list[Row], setting: str, seed: int) -> tuple[list[Row], list[Row]]:
    labels: dict[str, Counter[str]] = {}
    for row in rows:
        labels.setdefault(_key(row), Counter())[row_label(row)] += 1
    mixed = {key: counts for key, counts in labels.items() if len(counts) > 1}
    if setting == "drop":
        return _split(rows, lambda row: _key(row) not in mixed)
    winners: dict[str, str] = {}
    for key, counts in mixed.items():
        top = max(counts.values())
        tied = sorted(label for label, n in counts.items() if n == top)
        winners[key] = tied[0] if len(tied) == 1 else random.Random(f"{seed}:{key}").choice(tied)
    return _split(rows, lambda row: winners.get(_key(row), row_label(row)) == row_label(row))


def _balance(
    rows: list[Row], setting: str, ratio: float, seed: int
) -> tuple[list[Row], list[Row], list[Row]]:
    """``(rows, removed, added)``. cap: each class at most ``ratio`` x the smallest. oversample: classes under the
    median are raised toward it, never past ``ratio`` x their own size; copies are appended at the end."""
    by_label: dict[str, list[Row]] = {}
    for row in rows:
        by_label.setdefault(row_label(row), []).append(row)
    if len(by_label) < 2:
        return list(rows), [], []
    rng = random.Random(seed)
    if setting == "cap":
        limit = max(1, math.floor(min(len(group) for group in by_label.values()) * ratio))
        keep_ids: set[int] = set()
        for label in sorted(by_label):
            group = by_label[label]
            keep_ids.update(id(row) for row in (group if len(group) <= limit else rng.sample(group, limit)))
        kept, removed = _split(rows, lambda row: id(row) in keep_ids)
        return kept, removed, []
    median = statistics.median(len(group) for group in by_label.values())
    added: list[Row] = []
    for label in sorted(by_label):
        group = by_label[label]
        target = min(int(median), math.floor(len(group) * ratio))
        if target > len(group):
            added.extend(rng.choices(group, k=target - len(group)))
    return list(rows) + added, [], added


def apply_recipe(
    rows: list[Row],
    recipe: dict[str, Any] | None,
    *,
    task: str,
    max_len: int,
    eval_keys: set[str] | frozenset[str] = frozenset(),
    role: str = "train",
    seed: int = 1,
) -> tuple[list[Row], list[dict[str, Any]]]:
    """``(rows, steps)`` after every setting of ``recipe`` (missing keys keep their defaults), in the contract's order.

    ``role`` "val" skips class balance (validation is never capped or oversampled). Conflicts and balance apply to
    closed-label tasks only. A default recipe returns the same rows in the same order and no steps.
    """
    r = {**RECIPE_DEFAULTS, **(recipe or {})}
    closed = task in CLOSED_TASKS
    out = list(rows)
    steps: list[dict[str, Any]] = []
    if r["tidy_whitespace"]:
        tidied = [_tidy_row(row) for row in out]
        changed = [new for old, new in zip(out, tidied, strict=True) if new != old]
        steps.append(
            {
                **_step("tidy_whitespace", True, []),
                "examples": [example(row) for row in changed[:MAX_EXAMPLES]],
            }
        )
        out = tidied
    if r["drop_empty"]:
        out, dropped = _split(out, lambda row: bool(row_prompt(row).strip()) and bool(row_label(row).strip()))
        steps.append(_step("empty", "drop", dropped))
    if r["min_chars"]:
        out, dropped = _split(out, lambda row: len(row_prompt(row).strip()) >= r["min_chars"])
        steps.append(_step("min_chars", r["min_chars"], dropped))
    if r["too_long"] == "drop":
        out, dropped = _split(out, lambda row: row_chars(row) <= max_len * CHARS_PER_TOKEN)
        steps.append(_step("too_long", "drop", dropped))
    if closed and r["conflicts"] != "keep":
        out, dropped = _resolve_conflicts(out, r["conflicts"], seed)
        steps.append(_step("conflicts", r["conflicts"], dropped))
    if r["duplicates"] != "keep":
        copies = 1 if r["duplicates"] == "one" else int(r["max_copies"])
        out, dropped = _keep_copies(out, lambda row: (_key(row), row_label(row)), copies)
        steps.append(_step("duplicates", r["duplicates"], dropped))
    if r["near_duplicates"] == "one":
        out, dropped = _keep_copies(out, lambda row: (near_key(row_prompt(row)), row_label(row)), 1)
        steps.append(_step("near_duplicates", "one", dropped))
    if r["overlap"] == "drop_from_train":
        out, dropped = _split(out, lambda row: _key(row) not in eval_keys)
        steps.append(_step("overlap", "drop_from_train", dropped))
    if role == "train" and closed and r["balance"] != "none":
        out, dropped, added = _balance(out, r["balance"], float(r["balance_ratio"]), seed)
        steps.append(_step("balance", r["balance"], dropped, added))
    return out, steps


# -- issues ------------------------------------------------------------------------------------------------------


def find_issues(config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """What is wrong with the unfixed rows (main train split plus extra datasets) of a validated config.

    Each fix's ``removes``/``adds``/``rows_after`` come from applying that fix alone to those rows, so they are exact.
    ``validation_small``'s fix changes ``data.val_fraction``; its numbers come from carving validation again.
    """
    data = config["data"]
    seed, max_len = int(data["seed"]), int(config["hyper"]["max_len"])
    main, extras = load_sources(config, root)
    rows = main + [row for _, extra in extras for row in extra]
    task = dataset_task(config["dataset_id"], main, root)
    test_keys = split_keys(config["dataset_id"], "test", root)
    gold_keys = split_keys(config["dataset_id"], "gold", root)
    held = set(test_keys) | set(gold_keys)
    n = len(rows)
    issues: list[dict[str, Any]] = []
    recommended_recipe: dict[str, Any] = {}

    def project(setting: dict[str, Any]) -> tuple[dict[str, Any], list[Row]]:
        """The fix record for ``setting`` and the rows it removes, in order."""
        out, steps = apply_recipe(
            rows, setting, task=task, max_len=max_len, eval_keys=held, role="train", seed=seed
        )
        kept = {id(row) for row in out}
        removed = sum(step["removed"] for step in steps)
        added = sum(step["added"] for step in steps)
        return (
            {
                "target": "recipe",
                "setting": setting,
                "removes": removed,
                "adds": added,
                "rows_after": len(out),
            },
            [row for row in rows if id(row) not in kept],
        )

    def add(
        issue_id: str,
        title: str,
        severity: str,
        count: int,
        examples: list[Row],
        recommended: Any,
        fixes: list[tuple[dict[str, Any], str]],
    ) -> None:
        records = [{**fix, "label": label} for fix, label in fixes if fix["removes"] or fix["adds"]]
        issues.append(
            {
                "id": issue_id,
                "title": title,
                "severity": severity,
                "count": count,
                "share": round(count / n, 4) if n else 0.0,
                "examples": [example(row) for row in examples[:MAX_EXAMPLES]],
                "recommended": recommended,
                "fixes": records,
            }
        )
        chosen = next(
            (
                fix["setting"]
                for fix, _ in fixes
                if fix["target"] == "recipe" and next(iter(fix["setting"].values())) == recommended
            ),
            None,
        )
        if chosen:
            recommended_recipe.update(chosen)

    empty, gone = project({"drop_empty": True})
    if empty["removes"]:
        add(
            "empty",
            f"{empty['removes']} rows have an empty prompt or label.",
            "warn",
            empty["removes"],
            gone,
            True,
            [(empty, "Drop them")],
        )

    exact, exact_gone = project({"duplicates": "one"})
    if exact["removes"]:
        share = exact["removes"] / n
        cap, _ = project({"duplicates": "cap", "max_copies": int(data["recipe"]["max_copies"])})
        add(
            "duplicates",
            f"{exact['removes']} rows ({share:.1%}) repeat another row's prompt and label exactly.",
            "warn" if share >= DUPLICATE_SHARE else "info",
            exact["removes"],
            exact_gone,
            "one" if share >= DUPLICATE_SHARE else "keep",
            [(exact, "Keep one copy"), (cap, f"Keep at most {data['recipe']['max_copies']} copies")],
        )

    near, near_gone = project({"near_duplicates": "one"})
    more = near["removes"] - exact["removes"]
    if more > 0:
        exact_ids = {id(row) for row in exact_gone}
        # Only for a fixed label set: in open tasks (extract, snake boards) the numbers are often the whole point.
        worth = more >= NEAR_EXTRA_SHARE * n and task in CLOSED_TASKS
        add(
            "near_duplicates",
            f"{more} more rows differ from another only in case, spacing, numbers or {{{{placeholders}}}}.",
            "warn" if worth else "info",
            more,
            [row for row in near_gone if id(row) not in exact_ids],
            "one" if worth else "keep",
            [(near, "Keep one row per group")],
        )

    if task in CLOSED_TASKS:
        dropped, conflict_gone = project({"conflicts": "drop"})
        if dropped["removes"]:
            majority, _ = project({"conflicts": "majority"})
            add(
                "conflicts",
                f"{dropped['removes']} rows share a prompt with a row that has a different label.",
                "warn",
                dropped["removes"],
                conflict_gone,
                "drop",
                [(dropped, "Drop every row of those prompts"), (majority, "Keep the most common label")],
            )

    overlap, overlap_gone = project({"overlap": "drop_from_train"})
    if overlap["removes"]:
        seen = {_key(row) for row in rows}
        in_test = sum(1 for key in test_keys if key in seen)
        in_gold = sum(1 for key in gold_keys if key in seen)
        held_out = len(test_keys) + len(gold_keys)
        leaked = in_test + in_gold
        add(
            "overlap",
            f"{overlap['removes']} training rows have a prompt that is also in test or gold: {in_test} test and "
            f"{in_gold} gold rows ({leaked} of {held_out}, {leaked / max(held_out, 1):.1%}) will score better "
            "than they should.",
            "warn" if held_out and leaked / held_out > LEAK_WARN_SHARE else "info",
            overlap["removes"],
            overlap_gone,
            "drop_from_train",
            [(overlap, "Drop those rows from training")],
        )

    counts = class_counts(rows, task)
    if len(counts) > 1:
        (top, largest), (small, smallest) = next(iter(counts.items())), list(counts.items())[-1]
        ratio = largest / smallest
        if ratio >= BALANCE_REPORT_RATIO:
            capped, capped_gone = project({"balance": "cap", "balance_ratio": BALANCE_FIX_RATIO})
            over, _ = project({"balance": "oversample", "balance_ratio": BALANCE_FIX_RATIO})
            fixing = ratio >= BALANCE_FIX_RATIO
            cheap = (
                capped["removes"] <= BALANCE_CAP_MAX_LOSS * n
            )  # a cap that discards most of the data is the user's call
            add(
                "balance",
                f"{top!r} is {largest / n:.0%} of the training rows, {ratio:.1f}x the smallest class ({small!r}). "
                "Accuracy can look high by always guessing it; check per-class scores after training.",
                "warn" if fixing else "info",
                largest,
                capped_gone or [row for row in rows if row_label(row) == top],
                "cap" if fixing and cheap else "none",
                [
                    (capped, f"Cap each class at {BALANCE_FIX_RATIO:g}x the smallest"),
                    (over, f"Repeat small classes toward the median (up to {BALANCE_FIX_RATIO:g}x)"),
                ],
            )

    long, long_gone = project({"too_long": "drop"})
    if long["removes"]:
        share = long["removes"] / n
        add(
            "too_long",
            f"{long['removes']} rows ({share:.1%}) are longer than about {max_len} tokens and will be cut.",
            "warn" if share > TOO_LONG_SHARE else "info",
            long["removes"],
            long_gone,
            "drop" if share > TOO_LONG_SHARE else "truncate",
            [(long, "Drop them instead of cutting")],
        )

    train, val, _, split_n = _build(config, root)
    fraction = float(data["val_fraction"])
    if len(val) < VALIDATION_ROWS:
        upper = min(LIMITS["val_fraction"][1], VALIDATION_MAX_SHARE)
        wanted = min(upper, math.ceil(VALIDATION_ROWS / max(split_n, 1) * 100) / 100)
        fixes: list[dict[str, Any]] = []
        if wanted > fraction:
            raised, raised_val, _, _ = _build({**config, "data": {**data, "val_fraction": wanted}}, root)
            fixes.append(
                {
                    "target": "data",
                    "setting": {"val_fraction": wanted},
                    "label": f"Use {wanted:.0%} for validation",
                    "removes": max(0, len(train) - len(raised)),
                    "adds": 0,
                    "rows_after": len(raised),
                }
            )
        issues.append(
            {
                "id": "validation_small",
                "severity": "warn" if len(val) < VALIDATION_TINY else "info",
                "title": f"Validation has only {len(val)} rows (under {VALIDATION_ROWS}), so its scores are noisy.",
                "count": len(val),
                "share": round(len(val) / split_n, 4) if split_n else 0.0,
                "examples": [],
                "recommended": max(wanted, fraction),
                "fixes": fixes,
            }
        )

    if task in CLOSED_TASKS:
        # Judged on a random split, so the card stays (with its fix shown as on) after a stratified split is chosen.
        stratified = data.get("val_split") == "stratified"
        plain = {**config, "data": {k: v for k, v in data.items() if k != "val_split"}}
        rtrain, rval = _build(plain, root)[:2] if stratified else (train, val)
        missing = set(map(row_label, rtrain)) - set(map(row_label, rval))
        if missing:
            strat = {**plain, "data": {**plain["data"], "val_split": "stratified"}}
            strain, sval = (train, val) if stratified else _build(strat, root)[:2]
            still = set(map(row_label, strain)) - set(map(row_label, sval))
            count = sum(1 for row in rtrain if row_label(row) in missing)
            named = sorted(missing)
            names = ", ".join(map(repr, named[:VAL_CLASSES_NAMED])) + (
                " ..." if len(named) > VAL_CLASSES_NAMED else ""
            )
            issues.append(
                {
                    "id": "val_classes",
                    "severity": "warn",
                    "title": f"Classes missing from validation: {len(missing)} label{'s' if len(missing) > 1 else ''} ({names}) "
                    f"{'have' if len(missing) > 1 else 'has'} training rows but none held back, so validation cannot "
                    "show how the model does on them.",
                    "count": count,
                    "share": round(count / split_n, 4) if split_n else 0.0,
                    "examples": [],
                    "recommended": "stratified",
                    "fixes": [
                        {
                            "target": "data",
                            "setting": {"val_split": "stratified"},
                            "label": "Use a stratified split",
                            "removes": max(0, len(rtrain) - len(strain)),
                            "adds": max(0, len(strain) - len(rtrain)),
                            "rows_after": len(strain),
                        }
                    ]
                    if len(still) < len(missing)
                    else [],
                }
            )
    return {"issues": issues, "recommended_recipe": recommended_recipe, "rows": {"train": n, "val": len(val)}}
