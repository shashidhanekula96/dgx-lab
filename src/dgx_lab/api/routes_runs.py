"""Run records: list, inspect, rerun, delete, export, repro."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dgx_lab.api.common import _mutate_error
from dgx_lab.experiments import get_experiment, repo_root
from dgx_lab.paths import assert_under, data_root, ensure_data_layout
from dgx_lab.ports import API_PORT
from dgx_lab.promotion import evaluate_promotion
from dgx_lab.report import build_report, ordered_cases
from dgx_lab.run_details import run_details
from dgx_lab.tracking import create_run, delete_run, list_runs, load_run, read_json, run_dir

router = APIRouter()


class CreateRunBody(BaseModel):
    experiment_id: str | None = None
    config_path: str | None = None
    note: str | None = None


@router.get("/runs")
def runs() -> dict[str, Any]:
    ensure_data_layout()
    return {"data_root": str(data_root()), "runs": list_runs()}


@router.get("/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, Any]:
    try:
        run = load_run(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    metrics_path = run["path"] / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else None
    promotion = evaluate_promotion(run_id).to_dict()
    return {
        "meta": run["meta"],
        "config": run["config"],
        "path": str(run["path"]),
        "metrics": metrics,
        "promotion": promotion,
    }


@router.delete("/runs/{run_id}")
def run_delete(run_id: str, preview: bool = False) -> dict[str, Any]:
    try:
        return delete_run(run_id, preview=preview)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.post("/runs")
def create_run_endpoint(body: CreateRunBody) -> dict[str, Any]:
    ensure_data_layout()
    if body.config_path:
        path = Path(body.config_path)
        if not path.is_absolute():
            path = repo_root() / path
        try:  # experiment configs live under configs/; never read other files for an API caller
            path = assert_under(path, repo_root() / "configs")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="config_path must be a file under configs/") from exc
    elif body.experiment_id:
        try:
            exp = get_experiment(body.experiment_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        path = Path(exp["path"])
    else:
        raise HTTPException(status_code=400, detail="experiment_id or config_path required")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"config not found: {path}")
    extra = {"via": "api"}
    if body.note:
        extra["note"] = body.note
    run_id, dest = create_run(path, extra_meta=extra)
    return {"run_id": run_id, "path": str(dest)}


@router.post("/runs/{run_id}/rerun")
def rerun_endpoint(run_id: str) -> dict[str, Any]:
    try:
        prior = load_run(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    frozen = prior["path"] / "config.frozen.yaml"
    new_id, dest = create_run(
        frozen,
        extra_meta={"via": "api", "cli": "rerun", "rerun_of": run_id},
    )
    return {"run_id": new_id, "path": str(dest), "rerun_of": run_id}


@router.get("/runs/{run_id}/promotion")
def promotion_endpoint(run_id: str) -> dict[str, Any]:
    try:
        return evaluate_promotion(run_id).to_dict()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/cases")
def run_cases(run_id: str, failed: bool = False) -> dict[str, Any]:
    try:
        cases = ordered_cases(run_id, failed=failed)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"run_id": run_id, "cases": cases}


@router.get("/runs/{run_id}/profile")
def run_profile(run_id: str) -> dict[str, Any]:
    try:
        dest = run_dir(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    path = dest / "profile.json"
    if not dest.exists():
        raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
    profile = read_json(path) if path.exists() else None
    return {"run_id": run_id, "profile": profile}


@router.get("/runs/{run_id}/details")
def run_details_endpoint(run_id: str) -> dict[str, Any]:
    try:
        return run_details(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/report")
def run_report(run_id: str) -> dict[str, Any]:
    try:
        return build_report(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/export")
def run_export(run_id: str, kind: str = "metrics") -> FileResponse:
    if kind not in {"metrics", "cases"}:
        raise HTTPException(status_code=400, detail="kind must be metrics or cases")
    try:
        dest = run_dir(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    path = dest / f"{kind}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"missing {kind}.json")
    return FileResponse(path, filename=f"{run_id}-{kind}.json", media_type="application/json")


_GENERATION_KEYS = (
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "thinking",
    "concurrency",
)
_SHA_KEYS = ("dataset_sha256", "prompt_sha", "config_sha", "model_revision", "vllm_image", "git_commit")


def repro_commands(meta: dict[str, Any]) -> dict[str, Any]:
    """The ``dgxlab score`` and ``curl`` calls that rerun a pipeline run, plus its recorded shas."""
    run_id = str(meta.get("run_id") or "")
    shas = {key: meta.get(key) for key in _SHA_KEYS}
    if meta.get("via") != "pipeline" or not meta.get("model_id") or not meta.get("dataset_id"):
        return {
            "run_id": run_id,
            "kind": "experiment",
            "cli": shlex.join(["uv", "run", "dgxlab", "rerun", run_id, "--execute"]),
            "curl": shlex.join(
                ["curl", "-sS", "-X", "POST", f"http://127.0.0.1:{API_PORT}/api/runs/{run_id}/rerun"]
            ),
            "args": {},
            "shas": shas,
        }
    runner = meta.get("runner")
    endpoint = runner == "endpoint"
    recorded = meta.get("generation") if isinstance(meta.get("generation"), dict) else {}
    generation = {k: recorded[k] for k in _GENERATION_KEYS if endpoint and recorded.get(k) is not None}
    system_prompt = (recorded.get("system_prompt") or None) if endpoint else None
    args: dict[str, Any] = {
        "model_id": meta["model_id"],
        "dataset_id": meta["dataset_id"],
        "split": meta.get("split") or "gold",
        "runner": runner,
        "library_id": meta.get("library_id"),
        "limit": meta.get("row_limit"),
        "generation": generation or None,
        "system_prompt": system_prompt,
        "prompt_id": meta.get("prompt_id") or None,
        "judge_model": meta.get("judge_model") or None,
        "decision_adapter": meta.get("decision_adapter_mode")
        if meta.get("decision_adapter_mode") not in {None, "auto"}
        else None,
    }
    cli = [
        "uv",
        "run",
        "dgxlab",
        "score",
        "--model",
        str(args["model_id"]),
        "--dataset",
        str(args["dataset_id"]),
    ]
    cli += ["--split", str(args["split"])]
    for flag, key in (("--runner", "runner"), ("--library", "library_id"), ("--limit", "limit")):
        if args[key] is not None:
            cli += [flag, str(args[key])]
    for key, value in generation.items():
        cli += [f"--{key.replace('_', '-')}", ("on" if value else "off") if key == "thinking" else str(value)]
    if system_prompt:
        cli += ["--system-prompt", str(system_prompt)]
    if args["prompt_id"]:
        cli += ["--prompt-id", str(args["prompt_id"])]
    if args["judge_model"]:
        cli += ["--judge-model", str(args["judge_model"])]
    if args["decision_adapter"]:
        cli += ["--decision-adapter", str(args["decision_adapter"])]
    body = {key: value for key, value in args.items() if value is not None}
    curl = [
        "curl",
        "-sS",
        "-X",
        "POST",
        f"http://127.0.0.1:{API_PORT}/api/pipeline/run",
        "-H",
        "Content-Type: application/json",
        "-d",
        json.dumps(body, separators=(",", ":")),
    ]
    return {
        "run_id": run_id,
        "kind": "pipeline",
        "cli": shlex.join(cli),
        "curl": shlex.join(curl),
        "args": body,
        "shas": shas,
    }


@router.get("/runs/{run_id}/repro")
def run_repro(run_id: str) -> dict[str, Any]:
    try:
        run = load_run(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return repro_commands({**run["meta"], "run_id": run_id})
