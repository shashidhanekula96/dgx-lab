# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Eval suites (Benchmarks in the UI): score several models on one kind of eval, with a single judge swap at the end.

A suite is one ``pipeline`` job. It serves each candidate once and scores every dataset on it. When the datasets'
library needs a judge, the predictions are saved without the judge pass (``awaiting_judge``). After the last
candidate the job swaps to the judge model once and judges every saved run (:func:`dgx_lab.pipeline.rejudge_run`).
Every (model, dataset) cell is an ordinary run under ``records/runs``, so Run detail, Compare and History show it.

The suite record is ``<lab>/eval-suites/<id>/suite.json``; the id is the job id.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.catalog import dataset_by_id, model_by_id
from dgx_lab.endpoints import CHAT_ENGINES, SWAP_ENGINES
from dgx_lab.jobs import Job, JobCancelled, get_job, submit
from dgx_lab.judging import judge_mode
from dgx_lab.libraries import library_for_task, require_library
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.pipeline import AWAITING_JUDGE, rejudge_run, run_pipeline, stop_on_cancel
from dgx_lab.tracking import write_json

KINDS: dict[str, dict[str, Any]] = {
    "classify": {
        "label": "Classification",
        "summary": "Does the model pick the right label: intent, category, sentiment, routing?",
        "tasks": ["categorize", "route"],
        "sample_dataset": "support-intent",
        "headline": ["accuracy", "macro_f1", "format_validity_rate"],
    },
    "extract": {
        "label": "Extraction and summaries",
        "summary": "Does the model pull the right span out of a passage, or summarize it faithfully?",
        "tasks": ["extract", "summarize"],
        "sample_dataset": "squad-v2",
        "headline": ["mean_f1", "exact_match", "rouge1"],
    },
    "instruct": {
        "label": "Instruction following",
        "summary": "Does the reply obey checkable instructions: length, format, words to use or avoid?",
        "tasks": ["instruct"],
        "sample_dataset": "instruct-checks",
        "headline": ["success_rate", "instruction_accuracy", "format_validity_rate"],
    },
    "probability": {
        "label": "Probability estimates",
        "summary": "How well calibrated are the model's probability estimates (e.g. how likely a customer is satisfied)?",
        "tasks": ["probability"],
        "sample_dataset": "support-csat",
        "headline": ["one_minus_brier", "format_validity_rate"],
    },
    "tools": {
        "label": "Tool use",
        "summary": "Does the model call the right functions with the right arguments, and hold back when none fits?",
        "tasks": ["toolcall"],
        "sample_dataset": "tool-calls-v2",
        "headline": [
            "exact_match",
            "name_accuracy",
            "arg_accuracy",
            "irrelevance_accuracy",
            "format_validity_rate",
        ],
    },
    "rag": {
        "label": "Grounded answers (RAG)",
        "summary": "Given retrieved passages, does the model answer from them, completely, without inventing facts?",
        "tasks": ["rag"],
        "sample_dataset": "rag-sample",
        "headline": [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness",
        ],
    },
    "generation": {
        "label": "Writing quality",
        "summary": "How good are open-ended answers: explanations, emails, rewrites, short creative pieces?",
        "tasks": ["generate"],
        "sample_dataset": "writing-tasks",
        "headline": ["rubric_mean", "win_rate", "checks_pass_rate"],
    },
    "expertise": {
        "label": "Domain expertise",
        "summary": "How much does the model know, domain by domain, on multiple-choice and short-answer questions?",
        "tasks": ["expert"],
        "sample_dataset": "expert-sample",
        "headline": ["accuracy", "format_validity_rate"],
    },
}
SPLITS = ("test", "gold")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_FINISHED = {"interrupted", "cancelled", "failed", "succeeded"}
_CELL_SUMMARY = ("model_id", "dataset_id", "task", "status", "run_id", "primary", "primary_value", "error")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _record_path(suite_id: str, root: Path | None = None) -> Path:
    if not _ID_RE.fullmatch(suite_id):
        raise ValueError(f"invalid eval suite id: {suite_id!r}")
    return ensure_data_layout(root or data_root()) / "eval-suites" / suite_id


def list_kinds(root: Path | None = None) -> list[dict[str, Any]]:
    """The registry for the UI, with each kind's default library and whether it needs a judge."""
    out = []
    for kind_id, kind in KINDS.items():
        library = library_for_task(kind["tasks"][0])
        out.append(
            {
                "id": kind_id,
                **kind,
                "library_id": library["id"],
                "needs_judge": bool(judge_mode(library)),
                "metric_definitions": library.get("definitions") or {},
            }
        )
    return out


def _library(dataset: dict[str, Any], library_id: str | None) -> dict[str, Any]:
    task = str(dataset.get("task") or "")
    return require_library(library_id, task) if library_id else library_for_task(task)


def plan_suite(config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate a suite request. Returns the normalized config plus warnings and the work it implies."""
    lab = ensure_data_layout(root or data_root())
    kind = KINDS.get(str(config.get("kind") or ""))
    if kind is None:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    datasets = list(dict.fromkeys(str(item) for item in config.get("dataset_ids") or []))
    models = list(dict.fromkeys(str(item) for item in config.get("models") or []))
    if not datasets:
        raise ValueError("choose at least one dataset")
    if not models:
        raise ValueError("choose at least one model")
    eval_split = str(config.get("eval_split") or "gold")
    if eval_split not in SPLITS:
        raise ValueError("eval_split must be test or gold")
    limit = config.get("limit")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100000
    ):
        raise ValueError("limit must be from 1 to 100000")
    library_id = config.get("library_id") or None
    judged = False
    rows = 0
    for dataset_id in datasets:
        dataset = dataset_by_id(dataset_id, lab_root=lab)
        if dataset.get("task") not in kind["tasks"]:
            raise ValueError(
                f"{dataset_id} is a {dataset.get('task')} set; {kind['label']} suites take {', '.join(kind['tasks'])}"
            )
        judged |= bool(judge_mode(_library(dataset, library_id)))
        split_rows = int((dataset.get("splits") or {}).get(eval_split) or 0)
        rows += min(split_rows, limit) if limit else split_rows
    for model_id in models:
        model = model_by_id(model_id, lab_root=lab)
        if not model.get("installed"):
            raise ValueError(f"{model_id} weights are not installed")
        if model.get("engine") not in CHAT_ENGINES or not model.get("attachable"):
            raise ValueError(f"{model_id} is not a chat model")
    judge_id = config.get("judge_model") or None
    warnings: list[str] = []
    if judged:
        if not judge_id:
            raise ValueError("these datasets are scored by a judge model: choose one")
        judge = model_by_id(str(judge_id), lab_root=lab)
        if (
            not judge.get("installed")
            or judge.get("engine") not in CHAT_ENGINES
            or not judge.get("attachable")
        ):
            raise ValueError("judge_model must be an installed chat model")
        if judge_id in models:
            warnings.append(
                f"{judge_id} is both a candidate and the judge; models tend to rate their own answers higher"
            )
    else:
        judge_id = None
    if kind["tasks"] == ["toolcall"]:
        prompted = [m for m in models if model_by_id(m, lab_root=lab).get("tool_calling") != "native"]
        if prompted:
            names = ", ".join(prompted)
            verb = "has" if len(prompted) == 1 else "have"
            warnings.append(
                f"{names} {verb} no native tool-call parser, so the tools are described in the prompt and the reply is read as JSON. "
                "Scores in this mode are not directly comparable with native tool calls."
            )
    normalized = {
        "name": str(config.get("name") or f"{kind['label']} suite").strip()[:120],
        "kind": config["kind"],
        "dataset_ids": datasets,
        "models": models,
        "judge_model": judge_id,
        "eval_split": eval_split,
        "limit": limit,
        "library_id": library_id,
    }
    swapped = {m for m in [*models, *([judge_id] if judge_id else [])] if _needs_swap(m, lab)}
    order = serving_order(models, judge_id, _serving_model(), swapped)
    loads = [m for m in [*order, *([judge_id] if judge_id else [])] if m in swapped]
    current = _serving_model()
    swaps = 0
    for model_id in loads:
        if model_id != current:
            swaps += 1
            current = model_id
    return {
        "config": normalized,
        "warnings": warnings,
        "needs_judge": judged,
        "estimate": {
            "cells": len(models) * len(datasets),
            "model_swaps": swaps,
            "candidate_calls": rows * len(models),
            "judge_rows": rows * len(models) if judged else 0,
        },
    }


def _serving_model() -> str | None:
    """The model the server is answering with right now, if any."""
    from dgx_lab.model_server import model_server_status

    try:
        status = model_server_status()
    except Exception:  # noqa: BLE001 - an unreachable server only means no swap is saved
        return None
    return str(status["model_id"]) if status.get("serving") and status.get("model_id") else None


def _needs_swap(model_id: str, lab: Path) -> bool:
    return str(model_by_id(model_id, lab_root=lab).get("engine")) in SWAP_ENGINES


def serving_order(
    models: list[str], judge_id: str | None, current: str | None, swapped: set[str] | None = None
) -> list[str]:
    """Candidates in the order that loads the fewest models: models that need no swap (Ollama, endpoints) first,
    then the one already serving, and a candidate that is also the judge last, so judging starts without a swap."""
    swapped = set(models) if swapped is None else swapped
    return sorted(models, key=lambda m: (m in swapped, m != current, m == judge_id))


def _served_name(model_id: str, lab: Path) -> str:
    card = model_by_id(model_id, lab_root=lab)
    return str(card.get("served_name") or model_id)


def _cell_from_result(cell: dict[str, Any], result: dict[str, Any], headline: list[str]) -> dict[str, Any]:
    metrics = result.get("metrics") or {}
    return {
        **cell,
        "status": result.get("status"),
        "run_id": result.get("run_id"),
        "primary": metrics.get("primary"),
        "primary_value": metrics.get("primary_value"),
        "metrics": {key: metrics.get(key) for key in headline if metrics.get(key) is not None},
        "by_slice": metrics.get("by_slice") or [],
        "criteria": metrics.get("criteria") or {},
        "kpi_ok": (result.get("kpi") or {}).get("ok"),
        "error": None,
    }


def run_suite(job: Job, config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    from dgx_lab.model_server import model_server_status, swap_model

    lab = ensure_data_layout(root or data_root())
    plan = plan_suite(config, lab)
    config = plan["config"]
    kind = KINDS[config["kind"]]
    directory = _record_path(job.id, lab)
    directory.mkdir(parents=True, exist_ok=True)
    tasks_by_dataset = {
        d: str(dataset_by_id(d, lab_root=lab, materialize=False).get("task") or kind["tasks"][0])
        for d in config["dataset_ids"]
    }
    cells: list[dict[str, Any]] = [
        {
            "model_id": model_id,
            "dataset_id": dataset_id,
            "task": tasks_by_dataset[dataset_id],
            "status": "queued",
        }
        for model_id in config["models"]
        for dataset_id in config["dataset_ids"]
    ]
    record: dict[str, Any] = {
        "id": job.id,
        "name": config["name"],
        "kind": config["kind"],
        "status": "running",
        "created_at": _now(),
        "config": config,
        "warnings": plan["warnings"],
        "estimate": plan["estimate"],
        "progress": {"phase": "generating", "done": 0, "total": len(cells)},
        "runs": cells,
    }

    def save(**changes: Any) -> None:
        record.update(changes)
        write_json(directory / "suite.json", record)

    def serve(model_id: str) -> None:
        if not _needs_swap(model_id, lab):
            return  # Ollama / OpenAI-compatible endpoint: nothing to load
        status = model_server_status()
        if not (status.get("serving") and status.get("model_id") == model_id):
            job.progress(0, 0, f"serving {model_id}")
            save(progress={**record["progress"], "serving": model_id})
            swap_model(model_id, job)

    save()
    judge_name = _served_name(config["judge_model"], lab) if config["judge_model"] else None
    try:
        status = model_server_status()
        current = status.get("model_id") if status.get("serving") else None
        swapped = {m for m in config["models"] if _needs_swap(m, lab)}
        order = serving_order(config["models"], config["judge_model"], current, swapped)
        done = 0
        for model_id in order:
            job.raise_if_cancelled()
            serve(model_id)
            for cell in (c for c in cells if c["model_id"] == model_id):
                job.raise_if_cancelled()
                cell["status"] = "running"
                save(
                    progress={
                        "phase": "generating",
                        "done": done,
                        "total": len(cells),
                        "model_id": model_id,
                        "dataset_id": cell["dataset_id"],
                    }
                )
                try:
                    with stop_on_cancel(job, lab):
                        result = run_pipeline(
                            model_id=model_id,
                            dataset_id=cell["dataset_id"],
                            split=config["eval_split"],
                            library_id=config["library_id"],
                            limit=config["limit"],
                            root=lab,
                            judge_model=judge_name,
                            defer_judge=judge_name is not None,
                            on_progress=lambda d, t, message: job.progress(d, t, f"{model_id} · {message}"),  # noqa: B023 - called synchronously
                        )
                    cell.update(_cell_from_result(cell, result, kind["headline"]))
                except JobCancelled:
                    cell["status"] = "cancelled"
                    raise
                except Exception as exc:  # noqa: BLE001 - one failing cell does not stop the suite
                    cell.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                done += 1
                save(runs=cells, progress={"phase": "generating", "done": done, "total": len(cells)})
        waiting = [cell for cell in cells if cell.get("status") == AWAITING_JUDGE]
        if waiting and judge_name:
            job.raise_if_cancelled()
            save(progress={"phase": "judging", "done": 0, "total": len(waiting)})
            serve(str(config["judge_model"]))
            for index, cell in enumerate(waiting):
                job.raise_if_cancelled()
                cell["status"] = "judging"
                save(
                    runs=cells,
                    progress={
                        "phase": "judging",
                        "done": index,
                        "total": len(waiting),
                        "model_id": cell["model_id"],
                        "dataset_id": cell["dataset_id"],
                    },
                )
                try:
                    with stop_on_cancel(job, lab):
                        result = rejudge_run(
                            str(cell["run_id"]),
                            judge_model=judge_name,
                            root=lab,
                            on_progress=lambda d, t, message: job.progress(  # called synchronously
                                d,
                                t,
                                f"judging {cell['model_id']}",  # noqa: B023
                            ),
                        )
                    cell.update(_cell_from_result(cell, result, kind["headline"]))
                except JobCancelled:
                    cell["status"] = AWAITING_JUDGE
                    raise
                except Exception as exc:  # noqa: BLE001 - the run keeps its predictions and can be judged again
                    cell.update(
                        status=AWAITING_JUDGE, error=f"judge pass failed: {type(exc).__name__}: {exc}"
                    )
            save(runs=cells, progress={"phase": "judging", "done": len(waiting), "total": len(waiting)})
        save(
            status="succeeded",
            finished_at=_now(),
            progress={"phase": "complete", "done": len(cells), "total": len(cells)},
        )
        return record
    except JobCancelled:
        save(status="cancelled", finished_at=_now(), runs=cells)
        raise
    except Exception as exc:
        save(status="failed", finished_at=_now(), runs=cells, error=f"{type(exc).__name__}: {exc}")
        raise


def start_suite(config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate, then submit one serialized ``pipeline`` job."""
    lab = ensure_data_layout(root or data_root())
    from dgx_lab.training.store import active_run as active_training_run

    running = active_training_run(lab)
    plan = plan_suite(config, lab)
    chosen = [
        *plan["config"]["models"],
        *([plan["config"]["judge_model"]] if plan["config"]["judge_model"] else []),
    ]
    if running and any(_needs_swap(m, lab) for m in chosen):
        raise ValueError(
            f"training run {running['id']} is using the GPU; wait for it to finish before starting an eval suite"
        )
    return submit(
        "eval-suite",
        "pipeline",
        lambda job: run_suite(job, plan["config"], lab),
        params=plan["config"],
        root=lab,
    )


def start_rejudge(run_id: str, judge_model: str, root: Path | None = None) -> dict[str, Any]:
    """Serve ``judge_model`` and (re)run one saved run's judge pass, as a job."""
    from dgx_lab.model_server import model_server_status, swap_model

    lab = ensure_data_layout(root or data_root())
    judge = model_by_id(judge_model, lab_root=lab)
    if not judge.get("installed") or judge.get("engine") not in CHAT_ENGINES or not judge.get("attachable"):
        raise ValueError("judge_model must be an installed chat model")

    def work(job: Job) -> dict[str, Any]:
        status = model_server_status()
        if _needs_swap(judge_model, lab) and not (
            status.get("serving") and status.get("model_id") == judge_model
        ):
            swap_model(judge_model, job)
        with stop_on_cancel(job, lab):
            return rejudge_run(
                run_id,
                judge_model=str(judge.get("served_name") or judge_model),
                root=lab,
                on_progress=lambda d, t, message: job.progress(d, t, message),
            )

    return submit(
        "rejudge", "pipeline", work, params={"run_id": run_id, "judge_model": judge_model}, root=lab
    )


def _refresh_judged(data: dict[str, Any], path: Path, root: Path | None) -> bool:
    """Cells left ``awaiting_judge`` pick up scores from a later re-judge of their run. True when any changed."""
    from dgx_lab.tracking import load_run, read_json

    headline = KINDS.get(str(data.get("kind")), {}).get("headline") or []
    changed = False
    for cell in data.get("runs") or []:
        if cell.get("status") != AWAITING_JUDGE or not cell.get("run_id"):
            continue
        try:
            record = load_run(str(cell["run_id"]), root)
        except (FileNotFoundError, ValueError):
            continue
        status = record["meta"].get("status")
        if status in {None, AWAITING_JUDGE}:
            continue
        metrics_path = record["path"] / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.exists() else {}
        cell.update(
            _cell_from_result(
                cell,
                {
                    "run_id": cell["run_id"],
                    "status": status,
                    "metrics": metrics,
                    "kpi": metrics.get("kpi") or {},
                },
                headline,
            )
        )
        changed = True
    return changed


def _reconcile(data: dict[str, Any], path: Path, root: Path | None) -> dict[str, Any]:
    """A record left ``running`` by a job that ended (crash, restart) takes the job's final status.

    A finished suite also picks up runs judged after it ended (Judge now).
    """
    if data.get("status") != "running":
        if _refresh_judged(data, path, root):
            write_json(path, data)
        return data
    try:
        job = get_job(str(data.get("id") or path.parent.name), root)
    except (FileNotFoundError, ValueError):
        return data
    if job.get("status") in _FINISHED:
        data.update(
            status=job["status"],
            finished_at=data.get("finished_at") or job.get("finished_at"),
            error=data.get("error") or job.get("error"),
        )
        write_json(path, data)
    return data


def _queued_record(suite_id: str, root: Path | None) -> dict[str, Any] | None:
    """The job has been submitted but has not written suite.json yet: show it as queued, not missing."""
    try:
        job = get_job(suite_id, root)
    except (FileNotFoundError, ValueError):
        return None
    if job.get("kind") != "eval-suite":
        return None
    config = job.get("params") or {}
    status = "running" if job.get("status") in {"queued", "running"} else job.get("status")
    return {
        "id": suite_id,
        "name": config.get("name") or "Eval suite",
        "kind": config.get("kind"),
        "status": status,
        "created_at": job.get("created_at"),
        "config": config,
        "warnings": [],
        "estimate": None,
        "error": job.get("error"),
        "progress": {
            "phase": "generating",
            "done": 0,
            "total": len(config.get("models") or []) * len(config.get("dataset_ids") or []),
        },
        "runs": [
            {
                "model_id": model_id,
                "dataset_id": dataset_id,
                "task": (KINDS.get(str(config.get("kind"))) or {"tasks": [""]})["tasks"][0],
                "status": "queued",
            }
            for model_id in config.get("models") or []
            for dataset_id in config.get("dataset_ids") or []
        ],
    }


def get_suite(suite_id: str, root: Path | None = None) -> dict[str, Any]:
    path = _record_path(suite_id, root) / "suite.json"
    if not path.is_file():
        queued = _queued_record(suite_id, root)
        if queued is not None:
            return queued
        raise FileNotFoundError(f"unknown eval suite: {suite_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return _reconcile(data, path, root) if isinstance(data, dict) else {}


def list_suites(root: Path | None = None) -> list[dict[str, Any]]:
    """Summaries for the polled list: no per-slice tables."""
    directory = ensure_data_layout(root or data_root()) / "eval-suites"
    out = []
    for path in sorted(directory.glob("*/suite.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        data = _reconcile(data, path, root)
        summary = {
            key: data.get(key)
            for key in (
                "id",
                "name",
                "kind",
                "status",
                "created_at",
                "finished_at",
                "progress",
                "error",
                "warnings",
            )
        }
        summary["models"] = (data.get("config") or {}).get("models") or []
        summary["judge_model"] = (data.get("config") or {}).get("judge_model")
        summary["runs"] = [{key: run.get(key) for key in _CELL_SUMMARY} for run in data.get("runs") or []]
        out.append(summary)
    return out
