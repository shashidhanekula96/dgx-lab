# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model x dataset sweeps: swap each served model once, then score all of its datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dgx_lab.catalog import dataset_by_id, model_by_id
from dgx_lab.checks import file_sha256
from dgx_lab.corpus import split_path
from dgx_lab.jobs import Job, JobCancelled
from dgx_lab.libraries import library_for_task, require_library
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.pipeline import SPLITS, config_sha, resolve_runner, run_pipeline, stop_on_cancel
from dgx_lab.prompts import get_prompt, prompt_sha
from dgx_lab.report import comparable_groups
from dgx_lab.settings import resolve_settings

SERVED_ENGINES = {"vllm", "jev"}
DECISION_TASKS = {"categorize", "route", "probability", "decide"}
_SCORED = {"passed", "failed_kpi"}


class _SwapJob:
    """Lets ``swap_model`` see the sweep's stop request without overwriting its cell progress."""

    def __init__(self, job: Job, done: int, total: int) -> None:
        self._job = job
        self._done = done
        self._total = total
        self.id = job.id

    def raise_if_cancelled(self) -> None:
        self._job.raise_if_cancelled()

    def progress(self, _done: int, _total: int, message: str = "") -> None:
        self._job.progress(self._done, self._total, message)

    def log(self, line: str) -> None:
        self._job.log(line)


def refuse_judge_sweep(library_id: str | None, datasets: list[str] | None = None) -> None:
    """Only one model is served at a time, so a sweep would either fail to reach the judge or make each model grade itself.

    Judged sets (RAG, open-ended generation) go through an eval suite, which swaps to the judge once at the end.
    """
    from dgx_lab.judging import judge_mode

    if library_id == "judge":
        raise ValueError(
            "the judge library is not available in sweeps: serve the judge and score judge runs one model at a time"
        )
    for dataset_id in datasets or []:
        try:
            task = str(dataset_by_id(dataset_id, materialize=False).get("task") or "")
            library = require_library(library_id, task) if library_id else library_for_task(task)
        except (FileNotFoundError, KeyError, ValueError):
            continue  # the sweep records an unknown dataset or unscored task as a failed cell
        if judge_mode(library):
            raise ValueError(
                f"{dataset_id} is scored by a judge model; run it as an eval suite, which serves the judge once after every model"
            )


def _supports(model: dict[str, Any], runner: str, task: str) -> bool:
    tasks = model.get("tasks") or []
    if tasks:
        return task in tasks
    return runner == "endpoint" or task in DECISION_TASKS


def _row_count(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _existing_run(
    model_id: str,
    dataset_id: str,
    runner: str,
    *,
    split: str,
    limit: int | None,
    library_id: str,
    prompt: str | None,
    config: str,
    lab: Path,
) -> str | None:
    """Newest run that a fresh score of this cell would be comparable with, or None."""
    path = split_path(dataset_id, split, lab)
    if not path.exists():
        return None
    digest = file_sha256(path)
    row_limit = limit if limit is not None and limit < _row_count(path) else None
    for (_, sha, library, group_limit), metas in comparable_groups(split, dataset_id, lab).items():
        if sha != digest or library != library_id or group_limit != row_limit:
            continue
        for meta in sorted(metas, key=lambda m: str(m.get("created_at") or ""), reverse=True):
            if (
                meta.get("model_id") == model_id
                and meta.get("runner") == runner
                and meta.get("prompt_sha") == prompt
                and meta.get("config_sha") == config
                and meta.get("status") in _SCORED
            ):
                return str(meta["run_id"])
    return None


def plan_cells(
    pairs: list[tuple[str, str]],
    *,
    prompt_id: str | None = None,
    library_id: str | None = None,
    generation: dict[str, Any] | None = None,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """One entry per (model, dataset) pair, with the runner, or the reason it cannot be scored."""
    lab = ensure_data_layout(root or data_root())
    prompt = get_prompt(prompt_id) if prompt_id else None
    out: list[dict[str, Any]] = []
    for model_id, dataset_id in pairs:
        model = model_by_id(model_id, lab_root=lab)
        task = str(dataset_by_id(dataset_id, lab_root=lab, materialize=False).get("task") or "")
        cell: dict[str, Any] = {
            "model_id": model_id,
            "dataset_id": dataset_id,
            "engine": model.get("engine"),
            "task": task,
        }
        try:
            cell["runner"] = resolve_runner(model, None)
            if not _supports(model, cell["runner"], task):
                raise ValueError(f"{model_id} does not score task {task}")
            if prompt is not None and cell["runner"] != "endpoint":
                raise ValueError("prompt templates require the endpoint runner")
            if prompt is not None and prompt["task"] != task:
                raise ValueError(f"prompt {prompt_id} is for task {prompt['task']}, not {task}")
            cell["library_id"] = (
                require_library(library_id, task) if library_id else library_for_task(task)
            )["id"]
            # The same resolver run_pipeline uses, so skip_existing compares like with like.
            settings = resolve_settings(
                model,
                generation=generation if cell["runner"] == "endpoint" else None,
                prompt_id=prompt_id,
                runner=cell["runner"],
                task=task,
            )
            used = get_prompt(settings["prompt_id"]) if settings["prompt_id"] else None
            cell["prompt_sha"] = prompt_sha(used) if used else None
            cell["config_sha"] = config_sha(
                generation=settings["generation"],
                system_prompt=settings["system_prompt"],
                judge_model=None,
                decision_adapter="auto",
            )
        except ValueError as exc:
            cell["status"] = "unsupported"
            cell["error"] = str(exc)
        out.append(cell)
    return out


def _order(cells: list[dict[str, Any]], served_now: str | None) -> list[str]:
    """Decision models first (no swap), then the served model, then each model to swap in."""
    models = list(dict.fromkeys(cell["model_id"] for cell in cells if "status" not in cell))

    def rank(model_id: str) -> int:
        engine = next(cell["engine"] for cell in cells if cell["model_id"] == model_id)
        if engine not in SERVED_ENGINES:
            return 0
        return 1 if model_id == served_now else 2

    return sorted(models, key=rank)


def run_sweep(
    job: Job,
    *,
    models: list[str],
    datasets: list[str],
    split: str = "gold",
    limit: int | None = None,
    generation: dict[str, Any] | None = None,
    prompt_id: str | None = None,
    library_id: str | None = None,
    judge_model: str | None = None,
    skip_existing: bool = True,
    cells: list[tuple[str, str]] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Score every (model, dataset) cell, or exactly ``cells`` when given. Failing cells are recorded."""
    from dgx_lab.model_server import model_server_status, swap_model

    if split not in SPLITS:
        raise ValueError("split must be train, test, or gold")
    refuse_judge_sweep(library_id, datasets)
    lab = ensure_data_layout(root or data_root())
    pairs = list(dict.fromkeys(cells or [(m, d) for m in models for d in datasets]))
    planned = plan_cells(pairs, prompt_id=prompt_id, library_id=library_id, generation=generation, root=lab)
    results: list[dict[str, Any]] = [
        {k: cell[k] for k in ("model_id", "dataset_id", "status", "error")}
        for cell in planned
        if "status" in cell
    ]
    swaps: list[dict[str, Any]] = []
    total = len(planned)
    # Only a model that answers counts: serving.json can outlive its container (reboot, crash).
    status = model_server_status()
    served_now = status["model_id"] if status["serving"] else None

    def record(cell: dict[str, Any], status: str, **extra: Any) -> None:
        results.append(
            {"model_id": cell["model_id"], "dataset_id": cell["dataset_id"], "status": status, **extra}
        )
        job.progress(len(results), total, f"{cell['model_id']} x {cell['dataset_id']}: {status}")

    job.progress(len(results), total, "planned")
    for model_id in _order(planned, served_now):
        job.raise_if_cancelled()
        todo = [cell for cell in planned if cell["model_id"] == model_id and "status" not in cell]
        pending = []
        for cell in todo:
            run_id = None
            if skip_existing:
                run_id = _existing_run(
                    model_id,
                    cell["dataset_id"],
                    cell["runner"],
                    split=split,
                    limit=limit,
                    library_id=cell["library_id"],
                    prompt=cell["prompt_sha"],
                    config=cell["config_sha"],
                    lab=lab,
                )
            if run_id:
                record(cell, "skipped", run_id=run_id)
            else:
                pending.append(cell)
        if not pending:
            continue
        if todo[0]["engine"] in SERVED_ENGINES and model_id != served_now:
            job.log(f"swapping the model server to {model_id}")
            try:
                swapped = swap_model(model_id, _SwapJob(job, len(results), total))  # type: ignore[arg-type]
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed swap fails that model's cells only
                for cell in pending:
                    record(cell, "failed", error=f"swap failed: {exc}")
                continue
            served_now = model_id
            swaps.append({"model_id": model_id, "load_s": swapped.get("load_s")})
        for cell in pending:
            job.raise_if_cancelled()
            try:
                with stop_on_cancel(job, lab):
                    result = run_pipeline(
                        model_id=model_id,
                        dataset_id=cell["dataset_id"],
                        split=split,
                        library_id=library_id,
                        limit=limit,
                        root=lab,
                        generation=generation if cell["runner"] == "endpoint" else None,
                        prompt_id=prompt_id,
                        judge_model=judge_model,
                    )
            except JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - a failing cell is recorded and the sweep goes on
                if job.cancelled:
                    raise JobCancelled(f"{job.kind} job {job.id} stopped") from exc
                job.log(f"{model_id} x {cell['dataset_id']} failed: {exc}")
                record(cell, "failed", error=f"{type(exc).__name__}: {exc}")
                continue
            record(cell, "done", run_id=result["run_id"])
    return {"cells": results, "swaps": swaps}
