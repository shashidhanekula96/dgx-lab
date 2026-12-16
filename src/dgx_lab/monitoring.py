# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Local monitoring snapshots — disk, GPU, runtime, records (no remote telemetry)."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dgx_lab.catalog import model_by_id
from dgx_lab.host import check_host
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.tracking import list_runs, read_lock_record, records_dir


def _run(cmd: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def disk_usage(path: Path | None = None) -> dict[str, Any]:
    path = path or data_root()
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "total_gb": round(usage.total / (1024**3), 2),
        "used_gb": round(usage.used / (1024**3), 2),
        "free_gb": round(usage.free / (1024**3), 2),
    }


def gpu_snapshot() -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"ok": False, "error": "nvidia-smi not found"}
    proc = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()}
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        gpus.append(
            {
                "name": parts[0],
                "temp_c": _num(parts[1]),
                "util_pct": _num(parts[2]),
                "mem_used_mib": _num(parts[3]),
                "mem_total_mib": _num(parts[4]),
                "power_w": _num(parts[5]),
            }
        )
    return {"ok": True, "gpus": gpus}


def runtime_snapshot(root: Path | None = None) -> dict[str, Any]:
    root = ensure_data_layout(root or data_root())
    lock = read_lock_record(root=root)
    smoke_path = records_dir(root) / "smoke.latest.json"
    admit_path = records_dir(root) / "admit.latest.json"
    smoke = _read_optional(smoke_path)
    admit = _read_optional(admit_path)
    from dgx_lab.model_server import read_serving  # model_server imports this module

    model_dir: Path | None = None
    served = read_serving(root).get("model_id")
    if served:
        try:
            model_dir = Path(str(model_by_id(str(served), lab_root=root)["local_dir"]))
        except (KeyError, ValueError):
            model_dir = None
    return {
        "locked": lock is not None,
        "lock": lock,
        "smoke": smoke,
        "admit": admit,
        "model_present": bool(model_dir and model_dir.exists() and any(model_dir.glob("*.safetensors"))),
        "model_dir": str(model_dir) if model_dir else None,
    }


def lab_snapshot(*, probe_docker_gpu: bool = False) -> dict[str, Any]:
    """Aggregate local monitor payload for API / UI."""
    root = ensure_data_layout()
    host = check_host(probe_docker_gpu=probe_docker_gpu)
    runs = list_runs(root)
    by_status: dict[str, int] = {}
    for r in runs:
        st = str(r.get("status") or "unknown")
        by_status[st] = by_status.get(st, 0) + 1
    return {
        "ts": datetime.now(UTC).isoformat(),
        "data_root": str(root),
        "host": {
            "ok": host.ok,
            "summary": host.summary(),
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in host.checks],
        },
        "disk": disk_usage(root),
        "gpu": gpu_snapshot(),
        "runtime": runtime_snapshot(root),
        "runs": {"count": len(runs), "by_status": by_status, "recent": runs[:10]},
    }


def _num(value: str) -> float | None:
    text = value.strip().strip("[]")
    if text.upper() in {"", "N/A", "NOT SUPPORTED"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _read_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"error": f"invalid json: {path}"}
