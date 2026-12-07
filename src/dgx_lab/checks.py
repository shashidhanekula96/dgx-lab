# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Deterministic dataset checks. No model calls."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from dgx_lab.corpus import assert_dataset_id, dataset_dir, split_path
from dgx_lab.tracking import write_json

_SPLITS = ("train", "test", "gold")
_CONTAMINATION_FAIL = 0.01
_SKEW_WARN = 0.7
_MAX_PROMPT_CHARS = 16_000
_CLOSED_TASKS = {"categorize", "route"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], "missing"
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            return [], f"line {line_no} is not JSON ({exc.msg})"
        if not isinstance(row, dict):
            return [], f"line {line_no} is not an object"
        rows.append(row)
    return rows, None


def _schema_problem(row: dict[str, Any], split: str, index: int) -> str | None:
    row_id = row.get("id")
    if not isinstance(row_id, str) or not row_id.strip():
        return f"{split} row {index} has no id"
    if "reference" not in row or not isinstance(row.get("reference"), str):
        return f"{split} row {row_id} has no reference string"
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        return f"{split} row {row_id} has no user message"
    if not str(messages[0].get("content") or "").strip():
        return f"{split} row {row_id} has an empty prompt"
    return None


def _prompt(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        return str(messages[0].get("content") or "")
    return ""


@lru_cache(maxsize=400_000)  # data checks and training previews hash the same prompts many times
def prompt_key(text: str) -> str:
    """Whitespace- and case-insensitive hash of a prompt, used for duplicate detection."""
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().lower().encode("utf-8")).hexdigest()


def _prompt_hash(row: dict[str, Any]) -> str:
    return prompt_key(_prompt(row))


def _contamination_checks(
    loaded: dict[str, list[dict[str, Any]]], strict: bool = True
) -> list[dict[str, Any]]:
    """Share of eval rows whose normalized prompt also appears in train.

    Above 1% fails for datasets built from a ``build:`` card. Older hard-coded sets repeat
    prompts by design (support tickets, generated worlds), so for them it only warns.
    """
    train = {_prompt_hash(row) for row in loaded["train"]}
    out = []
    for split in ("gold", "test"):
        rows = loaded[split]
        dupes = sum(1 for row in rows if _prompt_hash(row) in train) if train else 0
        share = dupes / len(rows) if rows else 0.0
        over = share > _CONTAMINATION_FAIL
        check = {
            "name": f"contamination_train_{split}",
            "ok": not (over and strict),
            "detail": f"{dupes} of {len(rows)} {split} prompts also appear in train ({share:.1%})",
        }
        if over and not strict:
            check["severity"] = "warn"
        out.append(check)
    return out


def _skew_check(loaded: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    rows = loaded["train"]
    if not rows or rows[0].get("task") not in _CLOSED_TASKS:
        return None
    counts: dict[str, int] = {}
    for row in rows:
        ref = str(row.get("reference") or "").strip()
        counts[ref] = counts.get(ref, 0) + 1
    label, top = max(counts.items(), key=lambda item: item[1])
    share = top / len(rows)
    skewed = share > _SKEW_WARN
    check = {
        "name": "label_skew",
        "ok": True,
        "detail": f"largest train class {label!r} is {share:.0%} of {len(rows)} rows across {len(counts)} labels",
    }
    if skewed:
        check["severity"] = "warn"
    return check


def _length_check(loaded: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    bad = longest = 0
    for rows in loaded.values():
        for row in rows:
            size = len(_prompt(row).strip())
            longest = max(longest, size)
            bad += size == 0 or size > _MAX_PROMPT_CHARS
    check = {
        "name": "prompt_length",
        "ok": True,
        "detail": f"{bad} empty or over {_MAX_PROMPT_CHARS} chars; longest prompt {longest} chars",
    }
    if bad:
        check["severity"] = "warn"
    return check


def _card_summary(dataset_id: str, hashes: dict[str, str | None], root: Path | None) -> dict[str, Any]:
    """Source, license, split hashes, and build config from the catalog card and the build manifest."""
    from dgx_lab.catalog import datasets_config_dir
    from dgx_lab.paths import load_yaml

    card: dict[str, Any] = {}
    path = datasets_config_dir() / f"{dataset_id}.yaml"
    if path.exists():
        card = load_yaml(path)
    else:
        runtime_card = dataset_dir(dataset_id, root) / "card.json"
        if runtime_card.exists():
            try:
                card = json.loads(runtime_card.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                card = {}
    manifest: dict[str, Any] = {}
    manifest_path = dataset_dir(dataset_id, root) / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    return {
        "source": card.get("source") or manifest.get("source"),
        "license": card.get("license") or manifest.get("license"),
        "task": card.get("task") or manifest.get("task"),
        "sha256": hashes,
        "build": card.get("build") or manifest.get("build"),
        "built_at": manifest.get("built_at"),
        "evaluation_split": card.get("evaluation_split") or "gold",
    }


def cached_check(dataset_id: str, root: Path | None = None) -> dict[str, Any]:
    """The last ``checks.json`` when nothing it covers changed since; otherwise a fresh check.

    Hashing large splits takes seconds per dataset, so list views read the cache. Scoring
    always calls ``check_dataset`` directly.
    """
    assert_dataset_id(dataset_id)
    from dgx_lab.catalog import datasets_config_dir

    cached = dataset_dir(dataset_id, root) / "checks.json"
    inputs = [split_path(dataset_id, split, root) for split in _SPLITS]
    inputs += [
        cached.parent / "manifest.json",
        cached.parent / "card.json",
        datasets_config_dir() / f"{dataset_id}.yaml",
    ]
    if cached.exists():
        newest = max((path.stat().st_mtime for path in inputs if path.exists()), default=0.0)
        if cached.stat().st_mtime >= newest:
            try:
                return json.loads(cached.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
    return check_dataset(dataset_id, root)


def check_dataset(dataset_id: str, root: Path | None = None) -> dict[str, Any]:
    """Validate splits and write ``checks.json`` beside them."""
    assert_dataset_id(dataset_id)
    checks: list[dict[str, Any]] = []
    loaded: dict[str, list[dict[str, Any]]] = {}
    hashes: dict[str, str | None] = {}
    schema_problems: list[str] = []
    empty_refs: list[str] = []
    id_sets: dict[str, set[str]] = {}

    for split in _SPLITS:
        path = split_path(dataset_id, split, root)
        rows, err = _load_jsonl(path)
        hashes[split] = file_sha256(path) if path.exists() else None
        if err and err != "missing":
            schema_problems.append(f"{split}: {err}")
            loaded[split] = []
            id_sets[split] = set()
            continue
        if err == "missing":
            loaded[split] = []
            id_sets[split] = set()
            continue
        ids: set[str] = set()
        for index, row in enumerate(rows):
            problem = _schema_problem(row, split, index)
            if problem:
                schema_problems.append(problem)
                continue
            row_id = str(row["id"])
            if row_id in ids:
                schema_problems.append(f"{split} repeats id {row_id}")
            ids.add(row_id)
            if not str(row.get("reference") or "").strip():
                empty_refs.append(f"{split}:{row_id}")
        loaded[split] = rows
        id_sets[split] = ids

    card = _card_summary(dataset_id, hashes, root)
    evaluation_split = str(card.get("evaluation_split") or "gold")
    if evaluation_split not in _SPLITS:
        evaluation_split = "gold"
    eval_rows = loaded[evaluation_split]
    checks.append(
        {
            "name": "gold_present",
            "ok": len(eval_rows) > 0 and hashes[evaluation_split] is not None,
            "detail": f"{len(eval_rows)} {evaluation_split} evaluation rows"
            if eval_rows
            else f"{evaluation_split} evaluation split is missing or empty",
        }
    )
    checks.append(
        {
            "name": "schema",
            "ok": not schema_problems,
            "detail": "rows have id, reference, and prompt"
            if not schema_problems
            else "; ".join(schema_problems[:6]),
        }
    )
    checks.append(
        {
            "name": "references",
            "ok": not empty_refs,
            "detail": "every reference is non-empty"
            if not empty_refs
            else "empty reference: " + ", ".join(empty_refs[:8]),
        }
    )
    overlaps: list[str] = []
    for left, right in (("train", "test"), ("train", "gold"), ("test", "gold")):
        shared = id_sets[left] & id_sets[right]
        if shared:
            sample = ", ".join(sorted(shared)[:5])
            overlaps.append(f"{left} and {right} share {sample}")
    checks.append(
        {
            "name": "split_leakage",
            "ok": not overlaps,
            "detail": "no example id appears in more than one split" if not overlaps else "; ".join(overlaps),
        }
    )

    labels: dict[str, dict[str, int]] = {}
    counts: dict[str, int] = {}
    for split, rows in loaded.items():
        counts[split] = len(rows)
        bucket: dict[str, int] = {}
        for row in rows:
            ref = str(row.get("reference") or "").strip()
            if not ref:
                continue
            bucket[ref] = bucket.get(ref, 0) + 1
        labels[split] = bucket
    gold_labels = labels["gold"]
    checks.append(
        {
            "name": "label_inventory",
            "ok": True,
            "detail": f"gold has {len(gold_labels)} distinct references across {counts['gold']} rows",
        }
    )
    checks.extend(_contamination_checks(loaded, strict=bool(card["build"])))
    skew = _skew_check(loaded)
    if skew:
        checks.append(skew)
    checks.append(_length_check(loaded))
    ok = all(check["ok"] for check in checks)
    failed = [check for check in checks if not check["ok"]]
    summary = "ok" if ok else "; ".join(f"{check['name']}: {check['detail']}" for check in failed)
    report = {
        "dataset_id": dataset_id,
        "ok": ok,
        "summary": summary,
        "checks": checks,
        "labels": labels,
        "counts": counts,
        "hashes": hashes,
        "card": card,
    }
    dest = dataset_dir(dataset_id, root)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "checks.json", report)
    return report
