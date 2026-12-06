# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Requirements profiles and the ranked recommendation they produce from the KPI matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from dgx_lab.corpus import assert_dataset_id
from dgx_lab.experiments import repo_root
from dgx_lab.kpis import _cmp
from dgx_lab.paths import load_yaml
from dgx_lab.significance import compare_significance

OPS = {">=", "<=", ">", "<"}
SPLITS = {"train", "test", "gold"}
TARGETS = ("dataset", "task", "model")


def requirements_dir(config_root: Path | None = None) -> Path:
    return (config_root or repo_root()) / "configs" / "requirements"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_profile(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Profile must be a mapping")
    profile_id = assert_dataset_id(str(raw.get("id") or ""))
    split = str(raw.get("split") or "gold")
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    row_limit = raw.get("row_limit", "all")
    if row_limit in (None, "", "all"):
        row_limit = "all"
    elif row_limit == "any":
        pass  # newest comparable run at any row limit, like the matrix's default filter
    elif not isinstance(row_limit, int) or isinstance(row_limit, bool) or row_limit < 1:
        raise ValueError("row_limit must be any, all, or a positive integer")
    constraints = raw.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise ValueError("Profile needs at least one constraint")
    clean = [_validate_constraint(item, index) for index, item in enumerate(constraints)]
    weights = raw.get("weights") or {}
    if not isinstance(weights, dict) or not all(_number(w) and w > 0 for w in weights.values()):
        raise ValueError("weights must map dataset ids to positive numbers")
    return {
        "id": profile_id,
        "name": str(raw.get("name") or profile_id),
        "split": split,
        "row_limit": row_limit,
        "constraints": clean,
        "weights": {str(key): float(value) for key, value in weights.items()},
    }


def _validate_constraint(item: Any, index: int) -> dict[str, Any]:
    label = f"constraint {index + 1}"
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be a mapping")
    given = [key for key in TARGETS if item.get(key)]
    if len(given) != 1:
        raise ValueError(f"{label} needs exactly one of dataset, task or model")
    if item.get("op") not in OPS:
        raise ValueError(f"{label} op must be one of >=, <=, >, <")
    if not _number(item.get("value")):
        raise ValueError(f"{label} value must be a number")
    out: dict[str, Any] = {given[0]: str(item[given[0]]), "op": item["op"], "value": item["value"]}
    if given[0] != "model":
        if not item.get("metric"):
            raise ValueError(f"{label} needs a metric")
        out["metric"] = str(item["metric"])
    if given[0] == "dataset" and out["dataset"] != "*":
        assert_dataset_id(out["dataset"])
    return out


def _path(profile_id: str, config_root: Path | None) -> Path:
    return requirements_dir(config_root) / f"{assert_dataset_id(profile_id)}.yaml"


def load_profile(profile_id: str, config_root: Path | None = None) -> dict[str, Any]:
    path = _path(profile_id, config_root)
    if not path.exists():
        raise FileNotFoundError(f"Unknown requirements profile: {profile_id}")
    return validate_profile(load_yaml(path))


def list_profiles(config_root: Path | None = None) -> list[dict[str, Any]]:
    base = requirements_dir(config_root)
    if not base.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.yaml")):
        try:
            out.append(validate_profile(load_yaml(path)))
        except ValueError:
            continue
    return out


def save_profile(
    raw: dict[str, Any], config_root: Path | None = None, *, overwrite: bool = True
) -> dict[str, Any]:
    profile = validate_profile(raw)
    path = _path(profile["id"], config_root)
    if path.exists() and not overwrite:
        raise ValueError(f"Requirements profile already exists: {profile['id']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(profile, sort_keys=False, default_flow_style=None), encoding="utf-8")
    return profile


def delete_profile(profile_id: str, config_root: Path | None = None) -> dict[str, Any]:
    path = _path(profile_id, config_root)
    if not path.exists():
        raise FileNotFoundError(f"Unknown requirements profile: {profile_id}")
    path.unlink()
    return {"deleted": True, "id": profile_id}


def _constraint_datasets(profile: dict[str, Any], matrix: dict[str, Any]) -> list[list[str]]:
    """Datasets in scope for each constraint. ``*`` means the datasets the other constraints name."""
    tasks = {item["id"]: item.get("task") for item in matrix["datasets"]}
    active = [item["id"] for item in matrix["datasets"] if not item.get("empty")]
    scoped: list[list[str]] = []
    for item in profile["constraints"]:
        if "task" in item:
            scoped.append([ds for ds, task in tasks.items() if task == item["task"]])
        elif item.get("dataset") not in (None, "*"):
            scoped.append([item["dataset"]])
        else:
            scoped.append([])
    named = list(dict.fromkeys(ds for group in scoped for ds in group))
    for item, group in zip(profile["constraints"], scoped, strict=False):
        if item.get("dataset") == "*":
            group.extend(named or active)
    return scoped


def _limit(profile: dict[str, Any]) -> int | None:
    return None if profile["row_limit"] in ("all", "any") else int(profile["row_limit"])


def _check_model(card: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    field = item["model"]
    actual = card.get(field)
    ok = _number(actual) and _cmp(float(actual), float(item["value"]), item["op"])
    return {
        "constraint": f"model.{field}",
        "dataset": None,
        "actual": actual,
        "threshold": item["value"],
        "op": item["op"],
        "ok": bool(ok),
    }


def _evaluate_model(
    profile: dict[str, Any],
    scoped: list[list[str]],
    model_id: str,
    card: dict[str, Any],
    cells: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    missing: dict[str, dict[str, Any]] = {}
    needed: set[str] = set()
    for item, datasets in zip(profile["constraints"], scoped, strict=False):
        if "model" in item:
            checks.append(_check_model(card, item))
            continue
        for dataset_id in dict.fromkeys(datasets):
            needed.add(dataset_id)
            cell = cells.get(dataset_id)
            if cell is None:
                missing[dataset_id] = {
                    "model_id": model_id,
                    "dataset_id": dataset_id,
                    "split": profile["split"],
                    "limit": _limit(profile),
                }
                continue
            actual = (
                cell["primary_value"] if item["metric"] == cell.get("primary") else cell.get(item["metric"])
            )
            ok = _number(actual) and _cmp(float(actual), float(item["value"]), item["op"])
            checks.append(
                {
                    "constraint": item["metric"],
                    "dataset": dataset_id,
                    "actual": actual,
                    "threshold": item["value"],
                    "op": item["op"],
                    "ok": bool(ok),
                }
            )
    failures = [_failure(check) for check in checks if not check["ok"]]
    have = [ds for ds in needed if ds in cells]
    weights = profile["weights"]
    total = sum(weights.get(ds, 1.0) for ds in have)
    score = sum(weights.get(ds, 1.0) * cells[ds]["primary_value"] for ds in have) / total if total else None
    return {
        "model_id": model_id,
        "meets_all": not failures and not missing,
        "checks": checks,
        "failures": failures,
        "missing": list(missing.values()),
        "score": score,
        "coverage": len(have) / len(needed) if needed else 1.0,
    }


def _failure(check: dict[str, Any]) -> str:
    where = f" on {check['dataset']}" if check["dataset"] else ""
    actual = (
        "no value"
        if check["actual"] is None
        else f"{check['actual']:.4g}"
        if _number(check["actual"])
        else str(check["actual"])
    )
    return f"{check['constraint']}{where} is {actual}, needs {check['op']} {check['threshold']}"


def _versus_next(
    top: dict[str, Any],
    nxt: dict[str, Any],
    profile: dict[str, Any],
    matrix: dict[str, Any],
    scoped: list[list[str]],
    root: Path | None,
) -> dict[str, Any] | None:
    cells = matrix["cells"]
    shared = {ds for group in scoped for ds in group}
    entries: list[dict[str, Any]] = []
    for dataset_id in sorted(shared):
        left = cells.get(top["model_id"], {}).get(dataset_id)
        right = cells.get(nxt["model_id"], {}).get(dataset_id)
        if not left or not right:
            continue
        sig = compare_significance(left["run_id"], right["run_id"], root)
        entries.append(
            {
                "dataset_id": dataset_id,
                **{
                    key: sig[key]
                    for key in (
                        "a",
                        "b",
                        "metric",
                        "n_paired",
                        "delta",
                        "ci_low",
                        "ci_high",
                        "p_value",
                        "tie",
                    )
                },
            }
        )
    if not entries:
        return None
    return {"model_id": nxt["model_id"], "entries": entries, "tie": all(entry["tie"] for entry in entries)}


def evaluate_requirements(
    profile: dict[str, Any],
    matrix: dict[str, Any],
    models: list[dict[str, Any]],
    root: Path | None = None,
) -> dict[str, Any]:
    profile = validate_profile(profile)
    scoped = _constraint_datasets(profile, matrix)
    cards = {str(card["id"]): card for card in matrix["models"] if not card.get("reference")}
    cards.update({str(card["id"]): {**cards.get(str(card["id"]), {}), **card} for card in models})
    ranked = [
        _evaluate_model(profile, scoped, model_id, cards[model_id], matrix["cells"].get(model_id, {}))
        for model_id in cards
    ]
    ranked.sort(
        key=lambda row: (
            not row["meets_all"],
            -row["score"] if row["score"] is not None else float("inf"),
            len(row["missing"]),
        )
    )
    for index, row in enumerate(ranked):
        row["rank"] = index + 1
    if len(ranked) > 1 and ranked[0]["meets_all"] and ranked[1]["meets_all"]:
        ranked[0]["versus_next"] = _versus_next(ranked[0], ranked[1], profile, matrix, scoped, root)
    return {"profile": profile, "ranked": ranked}
