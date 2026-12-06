"""Training rows: the train split (plus any extra datasets), cleaned by the recipe, minus a validation slice carved
out by prompt. Gold and test are never touched; they are only read to find prompts that also appear in training."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from dgx_lab.checks import prompt_key
from dgx_lab.corpus import load_split

REPORT_FILE = "data_report.json"
CLOSED_TASKS = (
    "categorize",
    "route",
)  # a fixed label set, so class counts and conflicting labels mean something
EXTRA_TAG = "_extra"  # marks extra-dataset rows while they are cleaned, so each can be weighted afterwards


def row_prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    if messages and isinstance(messages[0], dict):
        return (
            str(messages[-1].get("content") or "")
            if len(messages) > 1 and messages[0].get("role") == "system"
            else str(messages[0].get("content") or "")
        )
    return str(row.get("prompt") or "")


def row_label(row: dict[str, Any]) -> str:
    reference = row.get("reference")
    return (
        ""
        if reference is None
        else reference
        if isinstance(reference, str)
        else json.dumps(reference, sort_keys=True)
    )


def _stratified_keys(
    groups: dict[str, list[dict[str, Any]]], keys: list[str], val_fraction: float
) -> set[str]:
    """Prompts for validation, label by label: each label gets its share of rows (at least one prompt when it has two
    or more), and always keeps one prompt in training. A prompt with mixed labels counts under its most common one."""
    by_label: dict[str, list[str]] = {}
    for key in keys:  # already shuffled, so each label's prompts are in a seeded random order
        counts = Counter(row_label(row) for row in groups[key])
        by_label.setdefault(min(counts, key=lambda name: (-counts[name], name)), []).append(key)
    chosen: set[str] = set()
    for label_keys in by_label.values():
        if len(label_keys) < 2:
            continue
        target = max(1, round(sum(len(groups[key]) for key in label_keys) * val_fraction))
        taken = 0
        for key in label_keys[:-1]:
            if taken >= target:
                break
            chosen.add(key)
            taken += len(groups[key])
    return chosen


def split_rows(
    rows: list[dict[str, Any]],
    val_fraction: float,
    seed: int,
    limit: int | None = None,
    stratify: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(train, val)``. Rows with the same prompt always land on the same side, so validation never contains a
    prompt the model trained on. ``stratify`` keeps each label's share of rows in validation. ``limit`` caps the
    training side after the split. Deterministic for a given seed."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(prompt_key(row_prompt(row)), []).append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    if stratify:
        chosen = _stratified_keys(groups, keys, val_fraction)
        for key in keys:  # in the shuffled order, so any leading slice of validation is still mixed
            (val if key in chosen else train).extend(groups[key])
    else:
        target = max(1, round(len(rows) * val_fraction))
        for key in keys:
            (val if len(val) < target else train).extend(groups[key])
    random.Random(seed + 1).shuffle(train)
    if limit is not None:
        train = train[:limit]
    return train, val


def split_keys(dataset_id: str, split: str, root: Path | None = None) -> list[str]:
    """Prompt keys of one split, in order; empty when the split does not exist."""
    try:
        return [prompt_key(row_prompt(row)) for row in load_split(dataset_id, split, root)]
    except FileNotFoundError:
        return []


def eval_keys(dataset_id: str, root: Path | None = None) -> set[str]:
    """Prompt keys of the main dataset's test and gold splits (what ``overlap: drop_from_train`` removes)."""
    return set(split_keys(dataset_id, "test", root)) | set(split_keys(dataset_id, "gold", root))


def dataset_task(dataset_id: str, rows: list[dict[str, Any]], root: Path | None = None) -> str:
    """The task from the rows themselves (every built row carries it), else from the catalog card."""
    if rows and rows[0].get("task"):
        return str(rows[0]["task"])
    from dgx_lab.catalog import dataset_by_id

    try:
        return str(dataset_by_id(dataset_id, lab_root=root, materialize=False)["task"])
    except KeyError:
        return ""


def class_counts(rows: list[dict[str, Any]], task: str) -> dict[str, int]:
    return dict(Counter(row_label(row) for row in rows).most_common()) if task in CLOSED_TASKS else {}


def _sample_training_rows(
    rows: list[dict[str, Any]], *, limit: int | None, mode: str, task: str, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select training rows only. Proportional keeps class shares; balanced caps each class evenly.

    Balanced without an explicit limit uses the smallest class as the per-class target. It never invents
    examples; when a requested budget exceeds what's available, the actual count is reported.
    """
    if not rows:
        return [], {}
    if mode == "proportional" and limit is None:
        return list(rows), class_counts(rows, task)
    if task not in CLOSED_TASKS:
        target = min(len(rows), limit) if limit is not None else len(rows)
        selected = list(rows) if target == len(rows) else random.Random(seed).sample(rows, target)
        return selected, {}

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row_label(row), []).append(row)
    if len(groups) < 2:
        target = min(len(rows), limit) if limit is not None else len(rows)
        selected = list(rows) if target == len(rows) else random.Random(seed).sample(rows, target)
        return selected, class_counts(selected, task)

    labels = sorted(groups)
    if mode == "balanced":
        target = min(len(rows), limit) if limit is not None else min(map(len, groups.values())) * len(groups)
        quotas = {label: 0 for label in labels}
        remaining = target
        while remaining:
            eligible = [label for label in labels if quotas[label] < len(groups[label])]
            if not eligible:
                break
            each = max(1, remaining // len(eligible))
            before = remaining
            for label in eligible:
                take = min(each, len(groups[label]) - quotas[label], remaining)
                quotas[label] += take
                remaining -= take
                if remaining == 0:
                    break
            if remaining == before:
                break
    else:
        target = min(len(rows), limit) if limit is not None else len(rows)
        exact = {label: target * len(groups[label]) / len(rows) for label in labels}
        quotas = {label: int(exact[label]) for label in labels}
        remaining = target - sum(quotas.values())
        for label in sorted(labels, key=lambda item: (-(exact[item] - quotas[item]), item))[:remaining]:
            quotas[label] += 1

    rng = random.Random(seed)
    selected = [row for label in labels for row in rng.sample(groups[label], quotas[label])]
    rng.shuffle(selected)
    return selected, class_counts(selected, task)


def load_sources(
    config: dict[str, Any], root: Path | None = None
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    """The unfixed rows: the main train split and each extra dataset's train split (capped at its ``limit``)."""
    seed = int(config["data"]["seed"])
    main = load_split(config["dataset_id"], "train", root)
    task = dataset_task(config["dataset_id"], main, root)
    extras: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for spec in config["data"].get("extra_datasets") or []:
        rows = load_split(spec["dataset_id"], "train", root)
        other = dataset_task(spec["dataset_id"], rows, root)
        if rows and other != task:
            raise ValueError(
                f"extra dataset {spec['dataset_id']} is a {other} dataset; {config['dataset_id']} is {task}"
            )
        if spec["limit"] is not None and len(rows) > spec["limit"]:
            rows = random.Random(seed).sample(rows, spec["limit"])
        extras.append((spec, rows))
    return main, extras


def _weighted(rows: list[dict[str, Any]], weight: float, seed: int) -> list[dict[str, Any]]:
    """``rows`` repeated or thinned to ``weight`` times their number."""
    target = round(len(rows) * weight)
    if not rows or target == len(rows):
        return list(rows)
    rng = random.Random(seed)
    if target < len(rows):
        return rng.sample(rows, target)
    return rows * (target // len(rows)) + rng.sample(rows, target % len(rows))


def _build(
    config: dict[str, Any], root: Path | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], int]:
    """``(train, val, report, rows_split)``; ``rows_split`` is how many cleaned rows went into the split."""
    from dgx_lab.training.recipe import apply_recipe

    data = config["data"]
    recipe, seed = data["recipe"], int(data["seed"])
    main, extras = load_sources(config, root)
    task = dataset_task(config["dataset_id"], main, root)
    rows = list(main)
    for index, (_, extra) in enumerate(extras):
        rows.extend({**row, EXTRA_TAG: index} for row in extra)
    held = eval_keys(config["dataset_id"], root) if recipe["overlap"] == "drop_from_train" else set()
    common = {"task": task, "max_len": int(config["hyper"]["max_len"]), "eval_keys": held, "seed": seed}
    # Everything but class balance runs on all rows, before validation is carved out.
    cleaned, steps = apply_recipe(rows, recipe, role="val", **common)
    if extras:
        mixed = [row for row in cleaned if EXTRA_TAG not in row]
        for index, (spec, _) in enumerate(extras):
            part = [
                {k: v for k, v in row.items() if k != EXTRA_TAG}
                for row in cleaned
                if row.get(EXTRA_TAG) == index
            ]
            weighted = _weighted(part, float(spec["weight"]), seed + 1 + index)
            steps.append(
                {
                    "fix": "extra_dataset",
                    "setting": f"{spec['dataset_id']} x{spec['weight']:g}",
                    "removed": max(0, len(part) - len(weighted)),
                    "added": max(0, len(weighted) - len(part)),
                    "examples": [],
                }
            )
            mixed.extend(weighted)
        cleaned = mixed
    stratify = (
        data.get("val_split") == "stratified" and task in CLOSED_TASKS
    )  # open tasks have no labels to keep
    requested_limit = data["limit"]
    sampling = data.get("sampling", "proportional")
    # Proportional mode preserves the established seeded cap on the training side
    # of the prompt-disjoint split. Balanced mode samples an even class budget from it.
    split_limit = requested_limit if sampling == "proportional" else None
    train, val = split_rows(cleaned, float(data["val_fraction"]), seed, stratify=stratify, limit=split_limit)
    val = list(
        {id(row): row for row in val}.values()
    )  # an extra dataset's repeats never count twice in validation
    if recipe["balance"] != "none":
        train, balance_steps = apply_recipe(
            train,
            {"balance": recipe["balance"], "balance_ratio": recipe["balance_ratio"]},
            role="train",
            **common,
        )
        steps.extend(balance_steps)
        random.Random(seed + 2).shuffle(train)
    if sampling == "balanced":
        train, selected_classes = _sample_training_rows(
            train, limit=requested_limit, mode=sampling, task=task, seed=seed + 3
        )
    else:
        selected_classes = class_counts(train, task)
    if requested_limit is not None:
        if not data.get("fixed_val"):  # a learning curve keeps one validation set for every size
            # a quick check keeps the validation share too, or evaluating would cost more than training
            share = float(data["val_fraction"])
            val = val[: max(100, round(requested_limit * share / max(1e-6, 1 - share)))]
    report = {
        "rows_in": {"train": len(main), "extra": sum(len(extra) for _, extra in extras)},
        "rows_out": {"train": len(train), "val": len(val)},
        "sampling": {
            "mode": sampling,
            "requested": requested_limit,
            "selected": len(train),
            "classes": selected_classes,
        },
        "steps": steps,
        "classes_before": class_counts(main + [row for _, extra in extras for row in extra], task),
        "classes_after": class_counts(train, task),
    }
    return train, val, report, len(cleaned)


def build_training_rows(
    config: dict[str, Any], root: Path | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``(train, val, data_report)`` for a validated config."""
    train, val, report, _ = _build(config, root)
    return train, val, report


def write_report(run_dir: Path, report: dict[str, Any]) -> Path:
    """Write ``data_report.json`` into a run folder."""
    path = Path(run_dir) / REPORT_FILE
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def load_training_rows(
    config: dict[str, Any], root: Path | None = None, report_to: Path | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Train and validation rows for a validated config. ``report_to`` (a run folder) also gets ``data_report.json``."""
    train, val, report = build_training_rows(config, root)
    if report_to is not None:
        write_report(report_to, report)
    return train, val
