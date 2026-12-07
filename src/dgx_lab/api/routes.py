"""HTTP routes for the DGX Lab API. Area routers are mounted here."""

from __future__ import annotations

import socket
from typing import Any

from fastapi import APIRouter, HTTPException

from dgx_lab import __version__
from dgx_lab.api.common import _mutate_error
from dgx_lab.api.routes_arena import router as arena_router
from dgx_lab.api.routes_compare import router as compare_router
from dgx_lab.api.routes_datasets import router as datasets_router
from dgx_lab.api.routes_evals import router as evals_router
from dgx_lab.api.routes_jobs import router as jobs_router
from dgx_lab.api.routes_models import router as models_router
from dgx_lab.api.routes_pipeline import router as pipeline_router
from dgx_lab.api.routes_playground import router as playground_router
from dgx_lab.api.routes_runs import router as runs_router
from dgx_lab.api.routes_training import router as training_router
from dgx_lab.api.routes_training_data import router as training_data_router
from dgx_lab.api.routes_training_experiments import router as training_experiments_router
from dgx_lab.api.routes_vision import router as vision_router
from dgx_lab.catalog import phase_board
from dgx_lab.experiments import delete_experiment, get_experiment, list_experiments, repo_root
from dgx_lab.host import check_host, host_platform
from dgx_lab.libraries import list_libraries
from dgx_lab.monitoring import lab_snapshot
from dgx_lab.paths import data_root, ensure_data_layout, load_config
from dgx_lab.ports import API_PORT
from dgx_lab.tracking import read_lock_record

router = APIRouter()


@router.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "dgx-lab", "version": __version__, "hostname": socket.gethostname()}


@router.get("/host")
def host(probe_docker_gpu: bool = False) -> dict[str, Any]:
    report = check_host(probe_docker_gpu=probe_docker_gpu)
    return {
        "ok": report.ok,
        "hostname": socket.gethostname(),
        "platform": host_platform(),
        "summary": report.summary(),
        "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in report.checks],
    }


@router.get("/monitor")
def monitor(probe_docker_gpu: bool = False) -> dict[str, Any]:
    return lab_snapshot(probe_docker_gpu=probe_docker_gpu)


@router.get("/experiments")
def experiments() -> dict[str, Any]:
    return {"experiments": list_experiments()}


@router.get("/experiments/{experiment_id}")
def experiment_detail(experiment_id: str) -> dict[str, Any]:
    try:
        return get_experiment(experiment_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/experiments/{experiment_id}")
def experiment_delete(experiment_id: str, preview: bool = False) -> dict[str, Any]:
    try:
        return delete_experiment(experiment_id, preview=preview)
    except (FileNotFoundError, ValueError) as exc:
        raise _mutate_error(exc) from exc


@router.get("/runtime")
def runtime_status() -> dict[str, Any]:
    ensure_data_layout()
    lock = read_lock_record()
    return {
        "locked": lock is not None,
        "lock": lock,
        "data_root": str(data_root()),
    }


@router.get("/kpis")
def kpis() -> dict[str, Any]:
    path = repo_root() / "configs" / "kpis" / "tasks.yaml"
    smoke = repo_root() / "configs" / "kpis" / "default.yaml"
    return {
        "path": str(path),
        "config": load_config(path),
        "smoke": {"path": str(smoke), "config": load_config(smoke)},
    }


@router.get("/libraries")
def libraries() -> dict[str, Any]:
    return {"libraries": list_libraries()}


@router.get("/phases")
def phases() -> dict[str, Any]:
    return {"phases": phase_board()}


@router.get("/architecture")
def architecture() -> dict[str, Any]:
    return {
        "layers": [
            {"name": "frontend", "path": "web/", "binds": "127.0.0.1"},
            {"name": "api", "path": "src/dgx_lab/api/", "binds": f"127.0.0.1:{API_PORT}"},
            {
                "name": "jobs",
                "path": "src/dgx_lab/jobs.py",
                "role": "background builds, downloads, serve swaps, sweeps",
            },
            {"name": "harness", "path": "src/dgx_lab/", "role": "pipeline/scoring/kpis/matrix/requirements"},
            {
                "name": "serving",
                "path": "src/dgx_lab/model_server.py + deployments/",
                "role": "one vLLM model on loopback, swapped on demand",
            },
            {"name": "catalog", "path": "configs/models + configs/datasets", "role": "models and task sets"},
            {"name": "data", "path": "~/dgx-lab", "role": "models/datasets/records/jobs/audit"},
        ],
        "deferred": [
            "LoRA training run",
            "vision weight download",
            "multi-node serving",
            "game registry beyond Snake",
        ],
    }


router.include_router(arena_router)
router.include_router(compare_router)
router.include_router(datasets_router)
router.include_router(evals_router)
router.include_router(jobs_router)
router.include_router(models_router)
router.include_router(pipeline_router)
router.include_router(playground_router)
router.include_router(runs_router)
router.include_router(training_router)
router.include_router(training_data_router)
router.include_router(training_experiments_router)
router.include_router(vision_router)
