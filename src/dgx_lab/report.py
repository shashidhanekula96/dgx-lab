# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Experiment report: baseline lift, oracle gap, and a leaderboard on one file hash."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dgx_lab.explain import enrich_gates, scoring_explain
from dgx_lab.insights import fail_reason, run_insights
from dgx_lab.libraries import get_library
from dgx_lab.tracking import list_runs, load_cases, load_run, provenance, read_json, row_limit_value, run_dir


def _metrics(run_path: Path) -> dict[str, Any] | None:
    path = run_path / "metrics.json"
    if not path.exists():
        return None
    data = read_json(path)
    return data if isinstance(data, dict) else None


def _primary(metrics: dict[str, Any] | None) -> float | None:
    if not metrics or metrics.get("primary_value") is None:
        return None
    return float(metrics["primary_value"])


def _matches(
    meta: dict[str, Any],
    *,
    dataset_id: str,
    split: str,
    library_id: str,
    digest: str,
    runner: str,
    row_limit: int | None,
) -> bool:
    return (
        meta.get("dataset_id") == dataset_id
        and meta.get("split") == split
        and meta.get("library_id") == library_id
        and meta.get("dataset_sha256") == digest
        and meta.get("runner") == runner
        and row_limit_value(meta) == row_limit
    )


def _find_runner(
    *,
    root: Path | None,
    dataset_id: str,
    split: str,
    library_id: str,
    digest: str,
    runner: str,
    row_limit: int | None,
    exclude: str | None = None,
) -> dict[str, Any] | None:
    for meta in list_runs(root):
        if exclude and meta.get("run_id") == exclude:
            continue
        if _matches(
            meta,
            dataset_id=dataset_id,
            split=split,
            library_id=library_id,
            digest=digest,
            runner=runner,
            row_limit=row_limit,
        ):
            return meta
    return None


def build_report(run_id: str, root: Path | None = None) -> dict[str, Any]:
    loaded = load_run(run_id, root)
    meta = loaded["meta"]
    metrics = _metrics(loaded["path"])
    facts = provenance(meta, metrics)
    library = None
    if facts.get("library_id"):
        try:
            library = get_library(str(facts["library_id"]))
        except ValueError:
            library = None
    primary = _primary(metrics)
    runner = str(meta.get("runner") or (metrics or {}).get("runner") or "")
    dataset_id = str(facts.get("dataset_id") or "")
    split = str(facts.get("split") or "")
    library_id = str(facts.get("library_id") or "")
    digest = str(facts.get("dataset_sha256") or "")
    row_limit = facts.get("row_limit")
    row_limit = row_limit if isinstance(row_limit, int) else None

    baseline: dict[str, Any] | None = None
    oracle: dict[str, Any] | None = None
    if dataset_id and split and library_id and digest and primary is not None:
        if runner == "baseline":
            baseline = {
                "run_id": run_id,
                "primary_value": primary,
                "lift": 0.0,
                "note": "This run is the baseline.",
            }
        else:
            found = _find_runner(
                root=root,
                dataset_id=dataset_id,
                split=split,
                library_id=library_id,
                digest=digest,
                runner="baseline",
                row_limit=row_limit,
            )
            if found:
                other = _metrics(run_dir(str(found["run_id"]), root))
                other_primary = _primary(other)
                if other_primary is not None:
                    baseline = {
                        "run_id": found["run_id"],
                        "primary_value": other_primary,
                        "lift": primary - other_primary,
                        "note": "Lift is this run minus the newest baseline on the same file hash and row limit.",
                    }
        if runner == "oracle":
            oracle = {
                "run_id": run_id,
                "primary_value": primary,
                "gap": 0.0,
                "note": "This run is the ceiling.",
            }
        else:
            found = _find_runner(
                root=root,
                dataset_id=dataset_id,
                split=split,
                library_id=library_id,
                digest=digest,
                runner="oracle",
                row_limit=row_limit,
            )
            if found:
                other = _metrics(run_dir(str(found["run_id"]), root))
                other_primary = _primary(other)
                if other_primary is not None:
                    oracle = {
                        "run_id": found["run_id"],
                        "primary_value": other_primary,
                        "gap": other_primary - primary,
                        "note": "Gap is the oracle primary minus this run on the same file hash and row limit.",
                    }

    n = int((metrics or {}).get("n") or 0) or None
    task = str(meta.get("task") or (metrics or {}).get("task") or "")
    scoring = scoring_explain(task, library, n)
    if metrics and isinstance(metrics.get("kpi"), dict):
        metrics = dict(metrics)
        kpi = dict(metrics["kpi"])
        kpi["gates"] = enrich_gates(list(kpi.get("gates") or []), n)
        metrics["kpi"] = kpi
    profile_path = loaded["path"] / "profile.json"
    profile = read_json(profile_path) if profile_path.exists() else None
    cases = _decision_tokens(load_cases(loaded["path"]), runner)
    insights = run_insights(cases, task=task, library=library, metrics=metrics)
    if runner == "decision" and insights["telemetry"].get("tokens_per_second") is not None:
        insights["telemetry"]["token_basis"] = (
            "One generated decision token per case, divided by model time. "
            "JEV records API usage when the server sends it."
        )
    _add_throughput_scalars(insights)

    return {
        "run_id": run_id,
        "meta": meta,
        "config": loaded["config"],
        "library": library,
        "scoring": scoring,
        "profile": profile,
        "insights": insights,
        "metrics": metrics,
        "cases_path": str(loaded["path"] / "cases.json"),
        "baseline": baseline,
        "oracle": oracle,
        "provenance": facts,
    }


def comparable_groups(
    split: str,
    dataset_id: str | None = None,
    root: Path | None = None,
) -> dict[tuple[str, str, str, int | None], list[dict[str, Any]]]:
    """Runs grouped by (dataset_id, file hash, library, row limit). Runs without a hash or library are skipped."""
    groups: dict[tuple[str, str, str, int | None], list[dict[str, Any]]] = {}
    for meta in list_runs(root):
        if meta.get("split") != split:
            continue
        if dataset_id is not None and meta.get("dataset_id") != dataset_id:
            continue
        digest = meta.get("dataset_sha256")
        library_id = meta.get("library_id")
        if not digest or not library_id or not meta.get("dataset_id"):
            continue
        key = (str(meta["dataset_id"]), str(digest), str(library_id), row_limit_value(meta))
        groups.setdefault(key, []).append(meta)
    return groups


def leaderboard(dataset_id: str, split: str, root: Path | None = None) -> dict[str, Any]:
    groups = {key[1:]: metas for key, metas in comparable_groups(split, dataset_id, root).items()}
    boards: list[dict[str, Any]] = []
    for (digest, library_id, row_limit), metas in groups.items():
        rows: list[dict[str, Any]] = []
        primary_name = None
        for meta in metas:
            metrics = _metrics(run_dir(str(meta["run_id"]), root))
            if not metrics or metrics.get("primary_value") is None:
                continue
            primary_name = metrics.get("primary")
            rows.append(
                {
                    "run_id": meta["run_id"],
                    "model_id": meta.get("model_id"),
                    "runner": meta.get("runner"),
                    "status": meta.get("status"),
                    "primary": metrics.get("primary"),
                    "primary_value": metrics.get("primary_value"),
                    "created_at": meta.get("created_at"),
                }
            )
        rows.sort(key=lambda row: (-float(row["primary_value"]), str(row.get("created_at") or "")))
        newest = max((str(row.get("created_at") or "") for row in rows), default="")
        boards.append(
            {
                "dataset_sha256": digest,
                "library_id": library_id,
                "row_limit": row_limit,
                "primary": primary_name,
                "newest": newest,
                "runs": rows,
            }
        )
    boards.sort(key=lambda board: board["newest"], reverse=True)
    return {"dataset_id": dataset_id, "split": split, "boards": boards}


def _add_throughput_scalars(insights: dict[str, Any]) -> None:
    """KPIs only listed numbers stored on metrics.json. Throughput lives on the case log."""
    catalog = insights.get("kpi")
    telemetry = insights.get("telemetry") or {}
    if not isinstance(catalog, dict):
        return
    scalars = catalog.setdefault("scalars", [])
    present = {str(item.get("name")) for item in scalars if isinstance(item, dict)}
    extras = (
        (
            "tokens_per_second",
            telemetry.get("tokens_per_second"),
            "Tokens per second",
            "Generated tokens divided by model time. A decision run counts one token per case.",
        ),
        (
            "cases_per_second",
            telemetry.get("cases_per_second"),
            "Cases per second",
            "Cases divided by the sum of per-case latency.",
        ),
        (
            "total_latency_ms",
            telemetry.get("total_latency_ms"),
            "Model time (ms)",
            "Sum of per-case latency. Wall-clock time is on the telemetry tab.",
        ),
    )
    for name, value, label, how in extras:
        if name in present or not isinstance(value, (int, float)):
            continue
        scalars.append({"name": name, "value": float(value), "label": label, "how": how})


def _decision_tokens(cases: list[dict[str, Any]], runner: str) -> list[dict[str, Any]]:
    """Decision runs emit one label. Older logs omitted that token, so tokens/s was blank."""
    if runner != "decision":
        return cases
    patched: list[dict[str, Any]] = []
    for case in cases:
        row = dict(case)
        if row.get("completion_tokens") is None:
            row["completion_tokens"] = 1
        patched.append(row)
    return patched


def ordered_cases(run_id: str, root: Path | None = None, *, failed: bool = False) -> list[dict[str, Any]]:
    loaded = load_run(run_id, root)
    cases = _decision_tokens(load_cases(loaded["path"]), str(loaded["meta"].get("runner") or ""))
    task = str(loaded["meta"].get("task") or "")
    if failed:
        cases = [case for case in cases if not case.get("ok")]
    out: list[dict[str, Any]] = []
    for case in cases:
        row = dict(case)
        row["fail_reason"] = fail_reason(row, task)
        out.append(row)
    out.sort(key=lambda case: (bool(case.get("ok")), str(case.get("id") or "")))
    return out
