# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Try one dataset row, or free text, on the served model with any settings. Writes nothing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from dgx_lab.catalog import dataset_by_id, model_by_id
from dgx_lab.corpus import load_split
from dgx_lab.endpoints import ENDPOINT_ENGINES
from dgx_lab.endpoints import resolve as resolve_endpoint
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.pipeline import (
    SPLITS,
    PipelineBusy,
    _assert_served,
    endpoint_completion,
    pipeline_progress,
)
from dgx_lab.ports import MODEL_BASE_URL
from dgx_lab.prompts import get_prompt, render
from dgx_lab.scoring import score_case
from dgx_lab.settings import (
    DEFAULT_MAX_TOKENS,
    SETTINGS_ENGINES,
    THINKING_MAX_TOKENS,
    model_params,
    resolve_settings,
    validate_generation,
)


def _refuse_when_busy(lab: Path) -> None:
    from dgx_lab.model_server import serving_busy

    if pipeline_progress(lab)["active"]:
        raise PipelineBusy("a score is running; try the playground when it finishes")
    busy = serving_busy()
    if busy:
        raise PipelineBusy(busy)


def _row(
    *,
    dataset_id: str | None,
    split: str,
    index: int,
    user: str | None,
    lab: Path,
) -> tuple[dict[str, Any], str | None]:
    """The row to send and its task. Free text needs no dataset; a dataset adds the task for scoring."""
    task = (
        str(dataset_by_id(dataset_id, lab_root=lab, materialize=False).get("task") or "")
        if dataset_id
        else None
    )
    if user is not None and user.strip():
        return {"messages": [{"role": "user", "content": user}]}, task
    if not dataset_id:
        raise ValueError("give a dataset row or some text to try")
    if split not in SPLITS:
        raise ValueError("split must be train, test, or gold")
    rows = load_split(dataset_id, split, lab)
    if not 0 <= index < len(rows):
        raise ValueError(f"{dataset_id}/{split} has {len(rows)} rows; index {index} is out of range")
    return rows[index], task


def try_playground(
    *,
    model_id: str,
    dataset_id: str | None = None,
    split: str = "gold",
    index: int = 0,
    user: str | None = None,
    system_prompt: str | None = None,
    prompt_id: str | None = None,
    generation: dict[str, Any] | None = None,
    root: Path | None = None,
    base_url: str = MODEL_BASE_URL,
    token: str = "",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    model = model_by_id(model_id, lab_root=lab)
    if model["engine"] not in SETTINGS_ENGINES:
        raise ValueError(f"{model_id} is a {model['engine']} model: the playground tries chat models")
    if system_prompt and prompt_id:
        raise ValueError("use prompt_id or system_prompt, not both")
    validate_generation(dict(generation or {}))
    _refuse_when_busy(lab)
    token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
    served = str(model.get("served_name") or model_id)
    if model["engine"] in ENDPOINT_ENGINES:
        endpoint = resolve_endpoint(model, default_base_url=base_url, default_token=token)
        base_url, token, served = endpoint.base_url, endpoint.token, endpoint.model
    try:
        _assert_served(base_url, token, served)
    except ValueError as exc:
        if model["engine"] in ENDPOINT_ENGINES:
            raise ValueError(
                f"{model['name']} is not reachable: {exc}. Check it on Models (Test connection)."
            ) from exc
        raise ValueError(f"{model['name']} is not serving. Serve it on Models.") from exc
    from_dataset = not (user and user.strip())
    row, task = _row(dataset_id=dataset_id, split=split, index=index, user=user, lab=lab)
    settings = resolve_settings(
        model, generation=generation, system_prompt=system_prompt, prompt_id=prompt_id, task=task
    )
    validate_generation(settings["generation"])
    if settings["prompt_id"]:
        prompt = get_prompt(settings["prompt_id"])
        if task and prompt["task"] != task:
            raise ValueError(
                f"prompt {prompt['id']} is for task {prompt['task']}, but {dataset_id} is {task}"
            )
        row = {**row, "messages": render(prompt, row)}
    reasoning = bool(model.get("reasoning"))
    out = endpoint_completion(
        row,
        model=served,
        base_url=base_url,
        token=token,
        max_tokens=THINKING_MAX_TOKENS if reasoning else DEFAULT_MAX_TOKENS,
        strip_reasoning=reasoning,
        client=client,
        generation=model_params(settings["generation"]),
        system_prompt=settings["system_prompt"] or None,
    )
    scored = score_case(task, out["text"], row) if from_dataset and task else None
    completion = out["completion_tokens"]
    seconds = out["latency_ms"] / 1000.0
    return {
        "messages": out["request"]["messages"],
        "params": out["request"]["params"],
        "raw": out["raw"],
        "prediction": out["text"],
        "reference": row.get("reference") if from_dataset else None,
        "scored": scored,
        "latency_ms": round(out["latency_ms"], 3),
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": completion,
        "tokens_per_second": round(completion / seconds, 3) if completion and seconds > 0 else None,
        "effective": settings,
    }
