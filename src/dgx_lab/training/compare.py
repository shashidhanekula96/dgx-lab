"""Side-by-side training runs: summary, settings that differ, loss curves and the tuned model's test score."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.report import comparable_groups
from dgx_lab.training import store
from dgx_lab.training.config import settings_label

MIN_RUNS, MAX_RUNS = 2, 6
_SKIP = {"name", "stub"}  # the name always differs; the stub knobs are a test hook


def flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}{key}"
        if not prefix and key in _SKIP:
            continue
        if isinstance(value, dict) and value:
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def label(path: str) -> str:
    """``hyper.lr_head`` -> ``lr head``, ``data.recipe.duplicates`` -> ``recipe duplicates``."""
    parts = path.split(".")
    if parts[0] in {"hyper", "laya", "lora", "data"} and len(parts) > 1:
        parts = parts[1:]
    return " ".join(parts).replace("_", " ")


def settings_diff(configs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    flat = {run_id: flatten(config) for run_id, config in configs.items()}
    paths = sorted({path for values in flat.values() for path in values})
    diff = []
    for path in paths:
        values = {run_id: values.get(path) for run_id, values in flat.items()}
        if len({repr(value) for value in values.values()}) > 1:
            diff.append({"path": path, "label": label(path), "values": values})
    return diff


def tuned_test(config: dict[str, Any], lab: Path) -> dict[str, Any] | None:
    """The newest scored result of the tuned model on its dataset's test split, or None."""
    from dgx_lab.api.routes_training import _newest_scored

    found = [
        hit
        for metas in comparable_groups("test", config["dataset_id"], lab).values()
        if (hit := _newest_scored(metas, config["name"], lab))
    ]
    if not found:
        return None
    best = max(found, key=lambda item: (item["created_at"], item["run_id"]))
    return {"value": best["value"], "metric": best["primary"], "run_id": best["run_id"]}


def compare(ids: list[str], root: Path | None = None) -> dict[str, Any]:
    """Raises ValueError for fewer than 2 or more than 6 ids, FileNotFoundError for an unknown run."""
    lab = ensure_data_layout(root or data_root())
    ids = list(dict.fromkeys(ids))
    if not MIN_RUNS <= len(ids) <= MAX_RUNS:
        raise ValueError(f"compare {MIN_RUNS} to {MAX_RUNS} runs, not {len(ids)}")
    runs, configs, curves = [], {}, {}
    for run_id in ids:
        summary = store.summary(run_id, lab)  # raises for a bad or unknown id
        config = store.read_config(run_id, lab)["config"]
        result = store.read_result(run_id, lab) or {}
        configs[run_id], curves[run_id] = config, store.read_metrics(run_id, lab)
        runs.append(
            {
                "id": run_id,
                "name": summary["name"],
                "summary": summary,
                "settings_label": settings_label(config),
                "best": summary["best"],
                "seconds": summary["seconds"],
                "energy_j": result.get("energy_j"),
                "peak_mem_gb": result.get("peak_mem_gb"),
                "test": tuned_test(config, lab),
            }
        )
    return {"runs": runs, "diff": settings_diff(configs), "curves": curves}
