# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Promotion rules — local, file-backed gates before a run is lab-promotable."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dgx_lab.tracking import load_run, read_json, read_lock_record


@dataclass
class PromotionCheck:
    name: str
    ok: bool
    detail: str


@dataclass
class PromotionReport:
    run_id: str
    promotable: bool
    checks: list[PromotionCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "promotable": self.promotable,
            "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks],
        }


def evaluate_promotion(
    run_id: str,
    *,
    root: Path | None = None,
) -> PromotionReport:
    """Apply promotion rules from the frozen experiment config + local lock/metrics."""
    run = load_run(run_id, root)
    cfg = run["config"]
    rules = cfg.get("promotion") or {}
    require_kpi = bool(rules.get("require_kpi_pass", True))
    require_lock = bool(rules.get("require_locked_runtime", True))

    checks: list[PromotionCheck] = []

    status = (run["meta"] or {}).get("status")
    checks.append(
        PromotionCheck(
            "run_status",
            status in {"passed", "promoted"},
            f"status={status}",
        )
    )

    metrics_path = run["path"] / "metrics.json"
    metrics: dict[str, Any] | None = None
    if metrics_path.exists():
        metrics = read_json(metrics_path)
    if require_kpi:
        kpi = (metrics or {}).get("kpi") or {}
        ok = bool(kpi.get("ok"))
        checks.append(
            PromotionCheck(
                "kpi_gates",
                ok,
                "KPI gates passed" if ok else f"KPI gates failed: {kpi.get('failures') or kpi}",
            )
        )
    else:
        checks.append(PromotionCheck("kpi_gates", True, "require_kpi_pass=false"))

    if require_lock:
        lock = read_lock_record(root=root)
        if lock is None:
            checks.append(PromotionCheck("runtime_lock", False, "no runtime.lock.json"))
        else:
            checks.append(
                PromotionCheck(
                    "runtime_lock",
                    True,
                    f"locked image={lock.get('image') or lock.get('vllm_image') or 'present'}",
                )
            )
    else:
        checks.append(PromotionCheck("runtime_lock", True, "require_locked_runtime=false"))

    promotable = all(c.ok for c in checks)
    return PromotionReport(run_id=run_id, promotable=promotable, checks=checks)
