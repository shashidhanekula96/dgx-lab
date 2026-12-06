"""Training config: one schema for every trainer, validated, with presets and derived numbers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Any

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
METHODS = ("full", "lora")
TRAINERS = ("laya", "lora")
STUB_ENV = "DGX_LAB_TRAINER_STUB"  # tests and e2e set this to allow the fake trainer
SCHEDULERS = ("cosine", "linear", "constant", "lr_range")  # lr_range only for mode lr_find
OPTIMIZERS = ("adamw", "adafactor")
CLASS_WEIGHTS = ("none", "balanced")
STOP_METRICS = ("val_loss", "val_score")
MODES = ("train", "lr_find")
LORA_TARGET_PRESETS = ("all-linear", "attention", "mlp")
EVALUATE_SPLITS = ("test", "gold")
KEEP_CHECKPOINTS = ("all", "best")
LAYA_ONLY = (
    "label_smoothing",
    "class_weights",
    "freeze_layers",
)  # hyper settings that only the Laya trainer has
MAX_EXTRA_DATASETS = 5
PRECISIONS = ("bf16", "fp32")
SAVE = ("best", "last")
VAL_SPLITS = (
    "random",
    "stratified",
)  # stratified keeps each label's share in validation (categorize and route)
TRAIN_SAMPLING = ("proportional", "balanced")  # sampling applies to train rows only
# Tasks each trainer can learn. Laya scores a choice among labels; LoRA learns the reference text.
TRAINER_TASKS = {
    "laya": ("categorize", "route"),
    "lora": ("categorize", "route", "extract", "summarize", "instruct", "toolcall"),
}
FULL_FINE_TUNE_MAX_B = 1.0  # parameters in billions; larger chat models are LoRA only

# (min, max) for numbers the UI offers. Anything outside is a validation error with the range in the message.
LIMITS: dict[str, tuple[float, float]] = {
    "epochs": (1, 50),
    "micro_batch": (1, 256),
    "grad_accum": (1, 512),
    "lr": (1e-7, 1e-2),
    "lr_encoder": (1e-7, 1e-2),
    "lr_head": (1e-7, 1e-2),
    "warmup_ratio": (0.0, 0.5),
    "weight_decay": (0.0, 0.5),
    "grad_clip": (0.0, 100.0),
    "max_len": (64, 8192),
    "eval_every": (0, 100000),
    "early_stop_patience": (0, 20),
    "val_fraction": (0.02, 0.3),
    "limit": (20, 10_000_000),
    "rank": (1, 256),
    "alpha": (1, 1024),
    "dropout": (0.0, 0.5),
    "noise_start": (0.01, 2.0),
    "noise_end": (0.01, 2.0),
    "group_size": (2, 32),
    "calib_rows": (10, 5000),
    "label_smoothing": (0.0, 0.2),
    "freeze_layers": (0, 64),
    "adam_beta2": (0.5, 0.99999),
    "min_delta": (0.0, 1.0),
    "min_chars": (0, 10_000),
    "max_copies": (1, 100),
    "balance_ratio": (1.0, 100.0),
    "weight": (0.1, 10.0),
    "lr_find_steps": (20, 1000),
    "lr_find_min": (1e-9, 1e-3),
    "lr_find_max": (1e-6, 1.0),
}

# Defaults per trainer. The Laya ones reproduce `scripts/fit-laya` exactly.
DEFAULTS: dict[str, dict[str, Any]] = {
    "laya": {
        "hyper": {
            "epochs": 2,
            "micro_batch": 8,
            "grad_accum": 8,
            "lr_encoder": 2.5e-5,
            "lr_head": 1.0e-4,
            "warmup_ratio": 0.0,
            "scheduler": "cosine",
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "max_len": 512,
            "precision": "bf16",
            "grad_checkpointing": True,
            "eval_every": 0,
            "early_stop_patience": 0,
            "save": "last",
            "optimizer": "adamw",
            "adam_beta2": 0.999,
            "stop_metric": "val_loss",
            "min_delta": 0.0,
            "label_smoothing": 0.0,
            "class_weights": "none",
            "freeze_layers": 0,
        },
        "laya": {"noise_start": 0.4, "noise_end": 0.1, "group_size": 4, "calib_rows": 400},
    },
    "lora": {
        "hyper": {
            "epochs": 3,
            "micro_batch": 4,
            "grad_accum": 4,
            "lr": 2.0e-4,
            "warmup_ratio": 0.03,
            "scheduler": "cosine",
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "max_len": 1024,
            "precision": "bf16",
            "grad_checkpointing": True,
            "eval_every": 0,
            "early_stop_patience": 2,
            "save": "best",
            "optimizer": "adamw",
            "adam_beta2": 0.999,
            "stop_metric": "val_loss",
            "min_delta": 0.0,
        },
        "lora": {
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "targets": "all-linear",
            "rslora": False,
            "merge": True,
        },
    },
}

# The data block. ``val_split`` stays out of a normalised config while it is "random", so older configs hash the same.
DATA_DEFAULTS: dict[str, Any] = {
    "limit": None,
    "val_fraction": 0.05,
    "seed": 1,
    "val_split": "random",
    "sampling": "proportional",
}

# Presets overlay the hyper block. They change how long and how hard, never what is learned.
PRESETS: list[dict[str, Any]] = [
    {
        "id": "quick",
        "name": "Quick check",
        "description": "A few minutes on a slice of the data. Use it to check the setup before a long run.",
        "limit": 500,
        "hyper": {"epochs": 1},
    },
    {
        "id": "balanced",
        "name": "Balanced",
        "description": "The defaults: enough passes to learn the task without memorising it.",
        "limit": None,
        "hyper": {},
    },
    {
        "id": "thorough",
        "name": "Thorough",
        "description": "More passes and a gentler learning rate. Slower; watch validation for overfitting.",
        "limit": None,
        "hyper": {"epochs_x": 2, "lr_x": 0.5},
    },
]

# What each recipe setting may be, and what it does when left alone (keep everything, change nothing).
RECIPE_DEFAULTS: dict[str, Any] = {
    "drop_empty": False,
    "min_chars": 0,
    "tidy_whitespace": False,
    "duplicates": "keep",
    "max_copies": 2,
    "near_duplicates": "keep",
    "conflicts": "keep",
    "overlap": "keep",
    "balance": "none",
    "balance_ratio": 3.0,
    "too_long": "truncate",
}
RECIPE_CHOICES: dict[str, tuple[str, ...]] = {
    "duplicates": ("keep", "one", "cap"),
    "near_duplicates": ("keep", "one"),
    "conflicts": ("keep", "drop", "majority"),
    "overlap": ("keep", "drop_from_train"),
    "balance": ("none", "cap", "oversample"),
    "too_long": ("truncate", "drop"),
}
RECIPE_BOOLS = ("drop_empty", "tidy_whitespace")
AFTER_DEFAULTS: dict[str, Any] = {"evaluate": None, "keep_checkpoints": "all"}
LR_FIND_DEFAULTS: dict[str, Any] = {"lr_find_steps": 100, "lr_find_min": 1e-7, "lr_find_max": 1e-2}

STR_CHOICES = {
    "scheduler": SCHEDULERS,
    "precision": PRECISIONS,
    "save": SAVE,
    "optimizer": OPTIMIZERS,
    "class_weights": CLASS_WEIGHTS,
    "stop_metric": STOP_METRICS,
}
BOOLS = ("grad_checkpointing", "merge", "rslora")


def stub_allowed() -> bool:
    return os.environ.get(STUB_ENV) == "1"


def trainer_for(engine: str) -> str:
    """The trainer a model card's engine uses."""
    if engine == "laya":
        return "laya"
    if engine in {"vllm", "jev"}:
        return "lora"
    raise ValueError(f"no trainer for engine {engine!r}")


def _number(name: str, value: Any, *, integer: bool) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    low, high = LIMITS[name]
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")
    if integer:
        if int(value) != value:
            raise ValueError(f"{name} must be a whole number")
        return int(value)
    return float(value)


_INTEGERS = {
    "epochs",
    "micro_batch",
    "grad_accum",
    "max_len",
    "eval_every",
    "early_stop_patience",
    "limit",
    "rank",
    "alpha",
    "group_size",
    "calib_rows",
    "freeze_layers",
    "min_chars",
    "max_copies",
    "lr_find_steps",
}


def _block(raw: Any, defaults: dict[str, Any], label: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    unknown = sorted(set(raw) - set(defaults))
    if unknown:
        raise ValueError(f"unknown {label} setting: {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for key, default in defaults.items():
        value = raw.get(key, default)
        if key in LIMITS:
            out[key] = _number(key, value, integer=key in _INTEGERS)
        elif key in STR_CHOICES:
            if value not in STR_CHOICES[key]:
                raise ValueError(f"{key} must be one of {', '.join(STR_CHOICES[key])}")
            out[key] = value
        elif key in BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            out[key] = value
        elif key == "targets":
            ok = value in LORA_TARGET_PRESETS or (
                isinstance(value, list) and value and all(isinstance(item, str) and item for item in value)
            )
            if not ok:
                raise ValueError(
                    f"targets must be one of {', '.join(LORA_TARGET_PRESETS)} or a list of layer names"
                )
            out[key] = value
        else:  # pragma: no cover - a default without a rule is a bug here
            out[key] = value
    return out


def apply_preset(config: dict[str, Any], preset_id: str, trainer: str) -> dict[str, Any]:
    """Return ``config`` with a preset's overlay applied on top of ``trainer``'s defaults ("laya" or "lora")."""
    preset = next((item for item in PRESETS if item["id"] == preset_id), None)
    if preset is None:
        raise ValueError(f"unknown preset {preset_id!r}")
    base = DEFAULTS["laya" if trainer == "stub" else trainer]["hyper"]
    overlay = dict(preset["hyper"])
    epochs_x = overlay.pop("epochs_x", None)
    lr_x = overlay.pop("lr_x", None)
    hyper = {**base, **dict(config.get("hyper") or {}), **overlay}
    if epochs_x:
        hyper["epochs"] = int(base["epochs"] * epochs_x)
    if lr_x:
        for key in ("lr", "lr_encoder", "lr_head"):
            if key in base:
                hyper[key] = base[key] * lr_x
    out = {**config, "hyper": hyper}
    if preset["limit"] is not None:
        out["data"] = {**dict(config.get("data") or {}), "limit": preset["limit"]}
    return out


def _recipe(raw: Any) -> dict[str, Any]:
    """The data-fix recipe with every default filled in. Unset means keep everything."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("data.recipe must be an object")
    unknown = sorted(set(raw) - set(RECIPE_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown recipe setting: {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for key, default in RECIPE_DEFAULTS.items():
        value = raw.get(key, default)
        if key in RECIPE_CHOICES:
            if value not in RECIPE_CHOICES[key]:
                raise ValueError(f"recipe {key} must be one of {', '.join(RECIPE_CHOICES[key])}")
            out[key] = value
        elif key in RECIPE_BOOLS:
            if not isinstance(value, bool):
                raise ValueError(f"recipe {key} must be true or false")
            out[key] = value
        else:
            out[key] = _number(key, value, integer=key in _INTEGERS)
    return out


def _extra_datasets(raw: Any, main_id: str) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_EXTRA_DATASETS:
        raise ValueError(f"extra_datasets must be a list of at most {MAX_EXTRA_DATASETS} datasets")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or set(item) - {"dataset_id", "limit", "weight"}:
            raise ValueError("each extra dataset may only set dataset_id, limit and weight")
        dataset_id = str(item.get("dataset_id") or "").strip()
        if not dataset_id or dataset_id == main_id or dataset_id in [d["dataset_id"] for d in out]:
            raise ValueError("extra datasets must be named, different from the main dataset, and listed once")
        out.append(
            {
                "dataset_id": dataset_id,
                "limit": None if item.get("limit") is None else _number("limit", item["limit"], integer=True),
                "weight": _number("weight", item.get("weight", 1.0), integer=False),
            }
        )
    return out


def _after(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - set(AFTER_DEFAULTS):
        raise ValueError("after may only set evaluate and keep_checkpoints")
    evaluate = raw.get("evaluate", AFTER_DEFAULTS["evaluate"])
    if evaluate is not None and evaluate not in EVALUATE_SPLITS:
        raise ValueError(f"after.evaluate must be empty or one of {', '.join(EVALUATE_SPLITS)}")
    keep = raw.get("keep_checkpoints", AFTER_DEFAULTS["keep_checkpoints"])
    if keep not in KEEP_CHECKPOINTS:
        raise ValueError(f"after.keep_checkpoints must be one of {', '.join(KEEP_CHECKPOINTS)}")
    return {"evaluate": evaluate, "keep_checkpoints": keep}


def validate_config(raw: dict[str, Any], model: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalised config with every default filled in. ``model`` is the base model's catalog card.

    Raises ``ValueError`` with a message a person can act on.
    """
    if not isinstance(raw, dict):
        raise ValueError("config must be an object")
    name = str(raw.get("name") or "").strip()
    if not ID_RE.match(name):
        raise ValueError(
            "name must be lowercase letters, digits, - or _ (1 to 64 characters, starting with a letter or digit)"
        )
    base_model = str(raw.get("base_model") or "").strip()
    dataset_id = str(raw.get("dataset_id") or "").strip()
    if not base_model or not dataset_id:
        raise ValueError("base_model and dataset_id are required")
    if name == base_model:
        raise ValueError("name must differ from the base model, so the base is never overwritten")
    trainer = str(raw.get("trainer") or "")
    if trainer == "stub":
        if not stub_allowed():
            raise ValueError("the stub trainer is for tests")
    else:
        if model is None:
            raise ValueError("base model card is required to choose a trainer")
        trainer = trainer_for(str(model.get("engine") or ""))
    method = str(raw.get("method") or ("full" if trainer == "laya" else "lora"))
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if trainer == "laya" and method != "full":
        raise ValueError("Laya models are trained with a full fine-tune")
    if trainer == "lora" and method == "full":
        params_b = float((model or {}).get("params_b") or 0)
        if params_b > FULL_FINE_TUNE_MAX_B:
            raise ValueError(
                f"a full fine-tune of a {params_b:g}B model needs several times its weight memory; use LoRA"
            )
    defaults = DEFAULTS["laya" if trainer in {"laya", "stub"} else "lora"]
    hyper_defaults = dict(defaults["hyper"])
    if trainer == "lora" and method == "full":
        hyper_defaults = {**hyper_defaults, "lr": 2.0e-5, "early_stop_patience": 2}
    data = raw.get("data") or {}
    if not isinstance(data, dict) or set(data) - {*DATA_DEFAULTS, "recipe", "extra_datasets", "fixed_val"}:
        raise ValueError(
            "data may only set limit, val_fraction, seed, val_split, sampling, recipe, extra_datasets and fixed_val"
        )
    seed = data.get("seed", DATA_DEFAULTS["seed"])
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("seed must be a whole number from 0 to 2147483647")
    clean_data: dict[str, Any] = {
        "limit": None if data.get("limit") is None else _number("limit", data["limit"], integer=True),
        "val_fraction": _number(
            "val_fraction", data.get("val_fraction", DATA_DEFAULTS["val_fraction"]), integer=False
        ),
        "seed": seed,
        "recipe": _recipe(data.get("recipe")),
        "extra_datasets": _extra_datasets(data.get("extra_datasets"), dataset_id),
    }
    val_split = data.get("val_split", DATA_DEFAULTS["val_split"])
    if val_split not in VAL_SPLITS:
        raise ValueError(f"val_split must be one of {', '.join(VAL_SPLITS)}")
    if val_split != DATA_DEFAULTS["val_split"]:
        clean_data["val_split"] = val_split
    sampling = data.get("sampling", DATA_DEFAULTS["sampling"])
    if sampling not in TRAIN_SAMPLING:
        raise ValueError(f"sampling must be one of {', '.join(TRAIN_SAMPLING)}")
    if sampling != DATA_DEFAULTS["sampling"]:
        clean_data["sampling"] = sampling
    if not isinstance(data.get("fixed_val", False), bool):
        raise ValueError("fixed_val must be true or false")
    if data.get("fixed_val"):  # stored only when set, so other configs keep their hash
        clean_data["fixed_val"] = True
    mode = raw.get("mode", "train")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    raw_hyper = raw.get("hyper") or {}
    if trainer == "lora" and isinstance(raw_hyper, dict):
        laya_only = [key for key in LAYA_ONLY if key in raw_hyper]
        if laya_only:
            raise ValueError(f"{', '.join(laya_only)} apply to Laya models only")
    out: dict[str, Any] = {
        "name": name,
        "base_model": base_model,
        "dataset_id": dataset_id,
        "trainer": trainer,
        "method": method,
        "data": clean_data,
        "hyper": _block(raw.get("hyper"), hyper_defaults, "hyper"),
        "mode": mode,
        "after": _after(raw.get("after")),
    }
    if (out["hyper"]["scheduler"] == "lr_range") != (mode == "lr_find"):
        raise ValueError("the lr_range scheduler is for mode lr_find, and lr_find uses nothing else")
    if mode == "lr_find":
        find = raw.get("lr_find") or {}
        if not isinstance(find, dict) or set(find) - set(LR_FIND_DEFAULTS):
            raise ValueError("lr_find may only set lr_find_steps, lr_find_min and lr_find_max")
        out["lr_find"] = {
            key: _number(key, find.get(key, default), integer=key in _INTEGERS)
            for key, default in LR_FIND_DEFAULTS.items()
        }
        if out["lr_find"]["lr_find_min"] >= out["lr_find"]["lr_find_max"]:
            raise ValueError("lr_find_min must be below lr_find_max")
        out["after"] = {"evaluate": None, "keep_checkpoints": "best"}
    if trainer == "stub":
        out["stub"] = dict(raw.get("stub") or {})
    if trainer in {"laya", "stub"}:
        out["laya"] = _block(raw.get("laya"), defaults["laya"], "laya")
        if out["laya"]["noise_end"] > out["laya"]["noise_start"]:
            raise ValueError("noise_end must not exceed noise_start")
    if trainer == "lora":
        out["lora"] = _block(raw.get("lora"), DEFAULTS["lora"]["lora"], "lora")
    if trainer == "lora" and method == "full":
        out.pop("lora", None)
    if out["hyper"]["precision"] == "fp32" and trainer == "lora":
        raise ValueError("fp32 is not offered for chat models; use bf16")
    return out


def effective_batch(config: dict[str, Any]) -> int:
    return int(config["hyper"]["micro_batch"]) * int(config["hyper"]["grad_accum"])


def derived(config: dict[str, Any], n_train: int) -> dict[str, int]:
    """Batch and step counts for ``n_train`` rows that take gradient updates."""
    batch = effective_batch(config)
    per_epoch = max(1, math.ceil(n_train / batch))
    return {
        "effective_batch": batch,
        "steps_per_epoch": per_epoch,
        "total_steps": per_epoch * int(config["hyper"]["epochs"]),
    }


def config_sha(config: dict[str, Any]) -> str:
    """Hash of everything that changes what gets learned."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def settings_label(config: dict[str, Any]) -> str:
    """One line such as ``LoRA r16 · lr 2e-4 · 3 epochs · batch 16``."""
    hyper = config["hyper"]
    lr = hyper.get("lr", hyper.get("lr_head"))
    head = f"LoRA r{config['lora']['rank']}" if config.get("lora") else "Full fine-tune"
    return " · ".join(
        [
            head,
            f"lr {lr:g}",
            f"{hyper['epochs']} epoch{'s' if hyper['epochs'] != 1 else ''}",
            f"batch {effective_batch(config)}",
        ]
    )
