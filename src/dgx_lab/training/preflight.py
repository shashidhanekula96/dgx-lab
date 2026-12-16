"""Pre-start check for a training config: what would block it, what to be careful about, and what it will cost.

``preflight`` never raises for a bad config. Every problem becomes a blocker (the run cannot start) or a warning
(it can, but read this first). The numbers come from the same code the run itself will use.
"""

from __future__ import annotations

import os
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from dgx_lab.catalog import dataset_by_id, list_models, model_by_id
from dgx_lab.checks import prompt_key
from dgx_lab.monitoring import gpu_snapshot
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.public_errors import public_message
from dgx_lab.training import store
from dgx_lab.training.baselines import baselines as simple_baselines
from dgx_lab.training.config import TRAINER_TASKS, apply_preset, derived, trainer_for, validate_config
from dgx_lab.training.data import CLOSED_TASKS, build_training_rows, row_label, row_prompt, split_keys
from dgx_lab.training.recipe import find_issues
from dgx_lab.training.register import CARD_ENGINES
from dgx_lab.training.runner import package_versions

INSTALL_HINT = "uv sync --extra decision --extra train"
NEEDED_PACKAGES = {"lora": ("peft", "accelerate"), "laya": ("laya",)}

# Starting estimates from one run each on the reference hardware (Laya batch 64; an 8B LoRA r16, batch 16, 256 tokens).
# Measured history on this machine overrides them.
HEURISTIC_S_PER_STEP: dict[str, dict[str, float]] = {
    "laya": {"s_per_step": 2.1, "batch": 64},
    "lora": {"s_per_step": 2.2, "batch": 16, "params_b": 8.0},
}
# Time outside the step loop: loading, each validation pass, and (LoRA) merging and verifying the full model.
OVERHEAD_S = {
    "laya": {"load": 10, "per_eval": 5, "finish": 20},
    "lora": {"load": 95, "per_eval": 22, "finish": 300},
}
MEMORY_HEADROOM = 0.9  # the OS and other processes share unified memory
BYTES_PER_PARAM = {
    "full": 16,
    "lora": 2,
}  # full: bf16 weights + grads + fp32 AdamW state; LoRA: frozen bf16 weights
ACT_GB_PER_KTOK_8B = (
    0.5  # activation memory per 1000 tokens per micro batch for an 8B model with checkpointing
)
CONTEXT_GB = 2.0  # CUDA context and allocator slack

LONG_RUN_S = 1800
# (low, high) learning rates that usually work, per (trainer family, method) and setting.
LR_RANGES: dict[tuple[str, str], dict[str, tuple[float, float]]] = {
    ("laya", "full"): {"lr_encoder": (2e-6, 1e-4), "lr_head": (1e-5, 1e-3)},
    ("lora", "lora"): {"lr": (5e-5, 1e-3)},
    ("lora", "full"): {"lr": (5e-6, 1e-4)},
}


def package_status() -> dict[str, str | None]:
    """Installed version (or None) of the packages a trainer needs."""
    versions = package_versions()
    return {name: versions.get(name) for name in ("peft", "accelerate", "laya")}


def gpu_state(lab: Path) -> dict[str, Any]:
    """What holds the GPU: ``{serving: model id | None, scoring: bool, training: run id | None}``."""
    from dgx_lab.jobs import active_job
    from dgx_lab.model_server import model_server_status
    from dgx_lab.pipeline import pipeline_progress

    run = store.active_run(lab)
    return {
        "serving": model_server_status().get("model_id") or None,
        "scoring": bool(pipeline_progress(lab)["active"] or active_job("pipeline")),
        "training": run["id"] if run else None,
    }


def _taken_names(lab: Path) -> set[str]:
    return {m["id"] for m in list_models(lab_root=lab)} | {r["name"] for r in store.list_runs(lab)}


def name_taken(name: str, lab: Path) -> bool:
    """True when a model card already uses ``name``: registering the result would fail after the whole run."""
    return name in {m["id"] for m in list_models(lab_root=lab)}


def next_name(name: str, lab: Path) -> str:
    """``name-2``, ``name-3``... the first one no model card or run uses."""
    taken = _taken_names(lab)
    n = 2
    while True:
        suffix = f"-{n}"
        candidate = name[: 64 - len(suffix)] + suffix
        if candidate not in taken:
            return candidate
        n += 1


def rerun_config(run_id: str, lab: Path) -> dict[str, Any]:
    """The stored config of ``run_id`` under a fresh name, ready for ``runner.start``."""
    config = dict(store.read_config(run_id, lab)["config"])
    config["name"] = next_name(str(config["name"]), lab)
    return config


def resolve_raw(raw: dict[str, Any], model: dict[str, Any] | None) -> dict[str, Any]:
    """``raw`` with its optional ``preset`` applied. Raises ValueError when the preset or the model is unusable."""
    preset = raw.get("preset")
    if not preset:
        return raw
    if raw.get("trainer") == "stub":
        trainer = "stub"
    elif model is None:
        raise ValueError("base model card is required to apply a preset")
    else:
        trainer = trainer_for(str(model.get("engine") or ""))
    return apply_preset({k: v for k, v in raw.items() if k != "preset"}, str(preset), trainer)


def _percentile(sorted_values: list[int], q: float) -> int:
    return sorted_values[int(q * (len(sorted_values) - 1))] if sorted_values else 0


def data_facts(
    config: dict[str, Any],
    dataset: dict[str, Any],
    lab: Path,
    rows: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Facts about the rows the run will learn from, after the recipe. ``rows`` is ``(train, val)`` when already built."""
    train, val = rows if rows is not None else build_training_rows(config, lab)[:2]
    keys = [prompt_key(row_prompt(row)) for row in train]
    repeats = Counter(keys)
    seen = set(keys)
    lengths = sorted(len(row_prompt(row)) for row in train)
    labels = Counter(row_label(row) for row in train) if dataset.get("task") in CLOSED_TASKS else Counter()
    return {
        "train_rows": len(train),
        "val_rows": len(val),
        "labels": dict(labels.most_common()),
        "imbalance": round(max(labels.values()) / len(train), 4) if labels and train else None,
        "duplicate_share": round(sum(1 for k in keys if repeats[k] > 1) / len(keys), 4) if keys else 0.0,
        "leak": {
            split: sum(1 for key in split_keys(config["dataset_id"], split, lab) if key in seen)
            for split in ("test", "gold")
        },
        "length": {
            "p50": _percentile(lengths, 0.5),
            "p95": _percentile(lengths, 0.95),
            "max": lengths[-1] if lengths else 0,
        },
    }


def _system_memory_gb() -> float | None:
    """Physical RAM in GB, or None where the OS does not say."""
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (AttributeError, OSError, ValueError):
        return None


def _gpu_total_gb() -> float | None:
    """The GPU's own memory; on unified-memory GPUs, where nvidia-smi reports no total, system RAM. None if unknown."""
    gpus = gpu_snapshot().get("gpus") or []
    total_mib = gpus[0].get("mem_total_mib") if gpus else None
    if total_mib:
        return round(total_mib / 1024.0, 1)
    return _system_memory_gb()


def estimate_memory_gb(config: dict[str, Any], params_b: float) -> float:
    hyper = config["hyper"]
    weights = params_b * BYTES_PER_PARAM["full" if config["method"] == "full" else "lora"]
    ktokens = int(hyper["micro_batch"]) * int(hyper["max_len"]) / 1000
    checkpointing = 1 if hyper["grad_checkpointing"] else 4
    activations = ktokens * ACT_GB_PER_KTOK_8B * checkpointing * max(params_b, 1.0) / 8.0
    return round(weights + activations + CONTEXT_GB, 1)


def _step_rate(run_id: str, lab: Path) -> float | None:
    """Seconds per optimizer step from a run's own step lines, so loading and merging do not count."""
    steps = store.read_metrics(run_id, lab)["steps"]
    if len(steps) < 3:
        return None
    span = steps[-1]["step"] - steps[0]["step"]
    return (steps[-1]["t"] - steps[0]["t"]) / span if span > 0 else None


def _seconds_per_step(config: dict[str, Any], params_b: float, lab: Path) -> tuple[float, str]:
    """Measured median from past succeeded runs of the same trainer and base model, else the heuristic."""
    measured = [
        rate
        for run in store.list_runs(lab)
        if run["state"] == "succeeded"
        and run["trainer"] == config["trainer"]
        and run["base_model"] == config["base_model"]
        and (rate := _step_rate(run["id"], lab))
    ]
    if measured:
        return statistics.median(measured), "measured"
    guide = HEURISTIC_S_PER_STEP["lora" if config["trainer"] == "lora" else "laya"]
    scale = (config["hyper"]["micro_batch"] * config["hyper"]["grad_accum"]) / guide["batch"]
    if "params_b" in guide:
        scale *= max(params_b, 0.1) / guide["params_b"]
    return guide["s_per_step"] * scale, "heuristic"


def _overhead_s(config: dict[str, Any], plan: dict[str, Any]) -> float:
    guide = OVERHEAD_S["lora" if config["trainer"] == "lora" else "laya"]
    every = config["hyper"]["eval_every"] or plan["steps_per_epoch"]
    evals = max(1, plan["total_steps"] // max(every, 1))
    merging = config["trainer"] != "lora" or config.get("lora", {}).get("merge", True)
    return guide["load"] + evals * guide["per_eval"] + (guide["finish"] if merging else 0)


def estimate(config: dict[str, Any], n_train: int, params_b: float | None, lab: Path) -> dict[str, Any]:
    plan = derived(config, n_train)
    seconds, basis = _seconds_per_step(config, params_b or 0.0, lab)
    memory = estimate_memory_gb(config, params_b) if params_b else None
    total_gb = _gpu_total_gb()
    overhead = _overhead_s(config, plan)
    return {
        **plan,
        "memory_gb": memory,
        "gpu_total_gb": total_gb,
        "fits": None if memory is None or total_gb is None else memory <= total_gb * MEMORY_HEADROOM,
        "time_s": round(seconds * plan["total_steps"] + overhead),
        "overhead_s": round(
            overhead
        ),  # the part of time_s that does not grow with the rows (a learning curve scales the rest)
        "time_basis": basis,
    }


def _warnings(config: dict[str, Any], data: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, str]]:
    """Settings and size warnings. Data problems (overlap with test/gold, imbalance, a small validation set) are issues."""
    out: list[dict[str, str]] = []

    def add(level: str, text: str) -> None:
        out.append({"level": level, "text": text})

    if data["train_rows"] < plan["effective_batch"]:
        add(
            "warn",
            f"Only {data['train_rows']} training rows for a batch of {plan['effective_batch']}: "
            "each epoch is one step. Lower micro batch or grad accum, or use more data.",
        )
    every = int(config["hyper"]["eval_every"])
    if every > plan["total_steps"]:
        add(
            "warn",
            f"eval_every is {every} but the run has only {plan['total_steps']} steps, so validation never runs.",
        )
    ranges = LR_RANGES.get(("lora" if config["trainer"] == "lora" else "laya", config["method"]), {})
    for key, (low, high) in ranges.items():
        value = float(config["hyper"][key])
        if value > high:
            add(
                "warn",
                f"{key} {value:g} is high for this method (usual range {low:g} to {high:g}); training may diverge.",
            )
        elif value < low:
            add(
                "warn",
                f"{key} {value:g} is low for this method (usual range {low:g} to {high:g}); it may barely learn.",
            )
    return out


def _choice_problem(rows: list[dict[str, Any]], dataset_id: str) -> str | None:
    """Laya learns to pick a label from the list in the prompt; say so early when the rows do not fit that shape."""
    from dgx_lab.laya_fit import one_hot
    from dgx_lab.pipeline import choice_options
    from dgx_lab.scoring import case_prompt

    sample = rows[:500]
    usable = sum(
        1 for row in sample if one_hot(choice_options(case_prompt(row)), str(row.get("reference") or ""))
    )
    if usable >= 0.5 * len(sample):
        return None
    return (
        f"{dataset_id}: only {usable} of {len(sample)} sampled rows list their labels in the prompt "
        '("Reply with exactly one label from: ...") with the right answer among them, which Laya needs. '
        "Pick a dataset whose prompts list the labels, or use LoRA."
    )


def _lookup(
    find: Any, item_id: Any, label: str, lab: Path, blockers: list[str], **kwargs: Any
) -> dict[str, Any] | None:
    if not item_id:
        return None
    try:
        return find(str(item_id), lab_root=lab, **kwargs)
    except KeyError:
        blockers.append(f"Unknown {label}: {item_id}")
        return None


def preflight(raw_config: Any, root: Path | None = None) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    raw = raw_config if isinstance(raw_config, dict) else {}
    blockers: list[str] = []
    model = _lookup(model_by_id, raw.get("base_model"), "base model", lab, blockers)
    dataset = _lookup(dataset_by_id, raw.get("dataset_id"), "dataset", lab, blockers, materialize=False)
    config: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    warnings: list[dict[str, str]] = []
    issues: list[dict[str, Any]] = []
    report: dict[str, Any] | None = None
    baselines: dict[str, Any] | None = None
    if not isinstance(raw_config, dict):
        blockers.append("config must be an object")
    elif model is not None or raw.get("trainer") == "stub":
        try:
            config = validate_config(resolve_raw(raw, model), model)
        except ValueError as exc:
            blockers.append(public_message(exc, "The training settings are not valid."))
    if config:
        stub = config["trainer"] == "stub"
        trainer = config["trainer"]
        if not stub and name_taken(config["name"], lab):
            blockers.append(f"A model named {config['name']} already exists. Pick another name.")
        if model is not None and not stub:
            if model["engine"] not in CARD_ENGINES:
                blockers.append(f"{model['name']} ({model['engine']}) cannot be trained here.")
            if not model["installed"]:
                blockers.append(f"{model['name']} has no weights on disk. Download it on Models.")
        if dataset is not None and not stub and dataset["task"] not in TRAINER_TASKS[trainer]:
            blockers.append(f"{trainer} training does not support {dataset['task']} datasets.")
        if not stub:
            have = package_status()
            missing = [name for name in NEEDED_PACKAGES[trainer] if not have.get(name)]
            if missing:
                blockers.append(
                    f"Missing package{'s' if len(missing) > 1 else ''} {', '.join(missing)}. Run: {INSTALL_HINT}"
                )
        gpu = gpu_state(lab)
        if gpu["serving"]:
            blockers.append(
                f"{gpu['serving']} is being served and holds the GPU. Stop it on Models, or start with stop_server."
            )
        if gpu["scoring"]:
            blockers.append("A score is running. Wait for it or stop it.")
        if gpu["training"]:
            blockers.append(f"Training run {gpu['training']} is already using the GPU.")
        if dataset is not None:
            try:
                train, val, report = build_training_rows(config, lab)
                data = data_facts(config, dataset, lab, (train, val))
                issues = find_issues(config, lab)["issues"]
                if dataset["task"] in CLOSED_TASKS:
                    baselines = simple_baselines(train, val)
            except (FileNotFoundError, ValueError) as exc:
                blockers.append(public_message(exc, "The training data could not be prepared."))
            else:
                if data["train_rows"] < 1:
                    blockers.append("The dataset has no training rows.")
                elif trainer == "laya" and dataset["task"] in TRAINER_TASKS["laya"]:
                    problem = _choice_problem(train, dataset["id"])
                    if problem:
                        blockers.append(problem)
        if data is not None:
            plan = estimate(config, data["train_rows"], (model or {}).get("params_b"), lab)
            if plan["fits"] is False:
                blockers.append(
                    f"Needs about {plan['memory_gb']:g} GB but the GPU has {plan['gpu_total_gb']:g} GB. "
                    "Lower micro batch or max_len, or use LoRA."
                )
            warnings = _warnings(config, data, plan)
            if plan["fits"] is None and plan["memory_gb"] is not None:
                warnings.append(
                    {
                        "level": "info",
                        "text": "GPU memory could not be read, so the memory fit was not checked.",
                    }
                )
            if plan["time_s"] > LONG_RUN_S and config["data"]["limit"] is None:
                warnings.append(
                    {
                        "level": "info",
                        "text": f"This run will take about {round(plan['time_s'] / 60)} minutes. "
                        "Try the Quick check preset first to confirm the setup.",
                    }
                )
    return {
        "ok": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "config": config,
        "issues": issues,
        "data_report": report,
        "baselines": baselines,
        "data": data
        or {
            "train_rows": 0,
            "val_rows": 0,
            "labels": {},
            "imbalance": None,
            "duplicate_share": 0.0,
            "leak": {"test": 0, "gold": 0},
            "length": {"p50": 0, "p95": 0, "max": 0},
        },
        "estimate": plan
        or {
            "effective_batch": None,
            "steps_per_epoch": None,
            "total_steps": None,
            "memory_gb": None,
            "fits": None,
            "time_s": None,
            "overhead_s": None,
            "time_basis": None,
        },
    }
