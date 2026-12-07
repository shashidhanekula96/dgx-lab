# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Model and dataset catalog. Files stay local; configs live in the repo."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from dgx_lab.arena_corpus import materialize as materialize_arena
from dgx_lab.audit import audit
from dgx_lab.endpoints import ENDPOINT_ENGINES, SWAP_ENGINES, ollama_has, ollama_models
from dgx_lab.endpoints import describe as describe_endpoint
from dgx_lab.eval_corpus import KINDS as EVAL_SETS
from dgx_lab.eval_corpus import materialize as materialize_eval
from dgx_lab.experiments import repo_root
from dgx_lab.paths import assert_under, data_root, ensure_data_layout, load_yaml
from dgx_lab.rlcd_corpus import materialize_generated
from dgx_lab.settings import card_defaults
from dgx_lab.tracking import read_lock_record

GENERIC_COMPOSE = "deployments/vllm.compose.yaml"
JEV_COMPOSE = "deployments/jev-vllm.compose.yaml"
DOWNLOAD_RECORD = ".dgx-lab-download.json"
# Today's serve values. A card's `serve:` block overrides them.
SERVE_DEFAULTS: dict[str, dict[str, Any]] = {
    "vllm": {"max_model_len": 8192, "gpu_memory_utilization": 0.75, "extra_args": [], "tool_parser": None},
    "jev": {"max_model_len": 4096, "gpu_memory_utilization": 0.75, "extra_args": []},
}
# vLLM's --tool-call-parser names (hermes, llama3_json, mistral, pythonic, ...).
_TOOL_PARSER = re.compile(r"^[a-z0-9_]{1,32}$")
MAX_MODEL_LEN_RANGE = (256, 262144)
GPU_MEMORY_RANGE = (0.1, 0.95)
_EXTRA_ARG = re.compile(r"^[A-Za-z0-9_.,:=/+-]{1,128}$")
# Flags the lab owns: loopback bind, token, port, served name and the two serve: numbers.
_RESERVED_FLAGS = {
    "--host",
    "--port",
    "--api-key",
    "--served-model-name",
    "--model",
    "--uds",
    "--max-model-len",
    "--gpu-memory-utilization",
    "--ssl-keyfile",
    "--ssl-certfile",
}


def serve_settings(raw: Any, *, engine: str = "vllm") -> dict[str, Any]:
    """Validated `serve:` block with today's defaults. Raises ValueError on bad values."""
    defaults = SERVE_DEFAULTS.get(engine, SERVE_DEFAULTS["vllm"])
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ValueError("serve must be a mapping")
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"unknown serve keys: {', '.join(sorted(unknown))}")
    max_len = raw.get("max_model_len", defaults["max_model_len"])
    low, high = MAX_MODEL_LEN_RANGE
    if isinstance(max_len, bool) or not isinstance(max_len, int) or not low <= max_len <= high:
        raise ValueError(f"serve.max_model_len must be an integer between {low} and {high}")
    util = raw.get("gpu_memory_utilization", defaults["gpu_memory_utilization"])
    low_u, high_u = GPU_MEMORY_RANGE
    if isinstance(util, bool) or not isinstance(util, (int, float)) or not low_u <= float(util) <= high_u:
        raise ValueError(f"serve.gpu_memory_utilization must be a number between {low_u} and {high_u}")
    extra = raw.get("extra_args", defaults["extra_args"]) or []
    if not isinstance(extra, list) or len(extra) > 24:
        raise ValueError("serve.extra_args must be a list of at most 24 strings")
    if extra and engine == "jev":
        raise ValueError("serve.extra_args is not supported by the jev compose file")
    for item in extra:
        if not isinstance(item, str) or not _EXTRA_ARG.match(item):
            raise ValueError(f"serve.extra_args has an unsafe value: {item!r}")
        if item.startswith("-") and not item.startswith("--"):
            raise ValueError(f"serve.extra_args flags must be long flags: {item!r}")
        if item.split("=", 1)[0] in _RESERVED_FLAGS:
            raise ValueError(f"serve.extra_args may not set {item.split('=', 1)[0]}")
    out = {"max_model_len": max_len, "gpu_memory_utilization": float(util), "extra_args": list(extra)}
    parser = raw.get("tool_parser")
    if parser is not None:
        if not isinstance(parser, str) or not _TOOL_PARSER.match(parser):
            raise ValueError("serve.tool_parser must be a vLLM tool-call parser name such as hermes")
        if any(
            item.split("=", 1)[0] in {"--enable-auto-tool-choice", "--tool-call-parser"} for item in extra
        ):
            raise ValueError("set the tool-call parser with serve.tool_parser, not extra_args")
        out["tool_parser"] = parser
    return out


def tool_calling(serve: Any) -> str:
    """``native`` when vLLM parses tool calls for this card (serve.tool_parser), else ``prompt``."""
    return "native" if isinstance(serve, dict) and serve.get("tool_parser") else "prompt"


def download_record(local_dir: Path) -> dict[str, Any] | None:
    """What the lab's download step recorded for these weights, if anything."""
    path = local_dir / DOWNLOAD_RECORD
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def models_config_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "models"


def datasets_config_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "configs" / "datasets"


_ROW_COUNTS: dict[str, tuple[int, int, int]] = {}


def _count_jsonl(path: Path) -> int:
    """Non-empty lines in a split. Cached by size and mtime: list views call this on every request."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return 0
    key = str(path)
    cached = _ROW_COUNTS.get(key)
    if cached and cached[:2] == (stat.st_size, stat.st_mtime_ns):
        return cached[2]
    with path.open("rb") as handle:
        count = sum(1 for line in handle if line.strip())
    _ROW_COUNTS[key] = (stat.st_size, stat.st_mtime_ns, count)
    return count


def _reserved_subfolders(config_root: Path | None) -> set[str]:
    names: set[str] = set()
    directory = models_config_dir(config_root)
    if not directory.exists():
        return names
    for path in directory.glob("*.yaml"):
        raw = load_yaml(path)
        subfolder = raw.get("subfolder")
        if subfolder:
            names.add(str(subfolder))
    return names


def _weight_files(local: Path, subfolder: str | None, reserved: set[str]) -> list[Path]:
    if not local.exists():
        return []
    root = local / subfolder if subfolder else local
    if not root.exists():
        return []
    found: list[Path] = []
    for path in root.rglob("*.safetensors"):
        if not path.is_file():
            continue
        if subfolder:
            found.append(path)
            continue
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] in reserved:
            continue
        found.append(path)
    return found


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


_UNSET = object()


def list_models(*, lab_root: Path | None = None, config_root: Path | None = None) -> list[dict[str, Any]]:
    lab = ensure_data_layout(lab_root or data_root())
    root = config_root
    reserved = _reserved_subfolders(root)
    out: list[dict[str, Any]] = []
    ollama_tags: Any = _UNSET
    for path in sorted(models_config_dir(root).glob("*.yaml")):
        raw = load_yaml(path)
        local_name = str(raw.get("local_dir") or path.stem)
        local = lab / "models" / local_name
        subfolder = str(raw["subfolder"]) if raw.get("subfolder") else None
        weights = _weight_files(local, subfolder, reserved)
        adapter_name = raw.get("adapter_dir")
        adapter = lab / "adapters" / str(adapter_name) if adapter_name else None
        adapter_ready = bool(adapter and adapter.exists() and any(adapter.iterdir()))
        installed = bool(weights)
        engine = str(raw.get("engine") or ("planned" if raw.get("role") == "planned" else "vllm"))
        attachable = raw.get("role") == "serve" and engine in {"laya", "vllm", "jev", "ollama", "openai"}
        endpoint = None
        if engine in ENDPOINT_ENGINES:
            endpoint = describe_endpoint(raw)
            if engine == "openai":
                installed = True  # nothing to download: the server holds the weights
            else:
                if ollama_tags is _UNSET:
                    ollama_tags = ollama_models()
                installed = ollama_has(endpoint["model"], ollama_tags)
                endpoint["server_up"] = ollama_tags is not None
        if raw.get("role") == "adapt":
            status = "adapter-ready" if adapter_ready else "base-ready" if installed else "missing"
        elif raw.get("role") == "planned":
            status = "installed" if installed else "planned"
        else:
            status = "installed" if installed else "missing"
        model_id = str(raw.get("id") or path.stem)
        record = download_record(local) or {}
        out.append(
            {
                "id": model_id,
                "name": raw.get("name") or path.stem,
                "repo": raw.get("repo"),
                "family": raw.get("family"),
                "modality": raw.get("modality"),
                "role": raw.get("role"),
                "phase": raw.get("phase"),
                "license": raw.get("license"),
                "tasks": raw.get("tasks") or [],
                "params_b": raw.get("params_b"),
                "dtype": raw.get("dtype"),
                "alignment": raw.get("alignment") or "",
                "engine": engine,
                "reasoning": bool(raw.get("reasoning")),
                "attachable": attachable,
                "subfolder": subfolder or "",
                "served_name": str(raw.get("served_name") or model_id),
                "local_dir": str(local),
                "installed": installed,
                "weight_files": len(weights),
                "size_gb": round(_dir_bytes(local) / (1024**3), 2) if installed else 0,
                "adapter_ready": adapter_ready,
                "status": status,
                "notes": raw.get("notes") or "",
                "trained_from": raw.get("trained_from"),
                "endpoint": endpoint,
                "needs_swap": engine in SWAP_ENGINES,
                "config_path": str(path),
                "play": raw.get("play") if isinstance(raw.get("play"), dict) else {},
                "campaign": raw.get("campaign") if isinstance(raw.get("campaign"), dict) else {},
                "serve": raw.get("serve") if isinstance(raw.get("serve"), dict) else {},
                "tool_calling": tool_calling(raw.get("serve")),
                "defaults": card_defaults(raw.get("defaults")),
                # Commit sha the weights were downloaded at; the card's own pin until then.
                "revision": record.get("revision") or raw.get("revision"),
                "revision_pin": raw.get("revision"),
                "downloaded_at": record.get("finished_at"),
            }
        )
    return out


def model_by_id(
    model_id: str,
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
) -> dict[str, Any]:
    for model in list_models(lab_root=lab_root, config_root=config_root):
        if model["id"] == model_id:
            return model
    raise KeyError(model_id)


def catalog_serve(model_id: str, *, lab_root: Path | None = None) -> dict[str, Any]:
    """Compose file and env for one loopback vLLM serve. Decision models are scored in-process."""
    card = model_by_id(model_id, lab_root=lab_root)
    engine = str(card.get("engine") or "")
    if engine == "laya":
        raise ValueError(f"{model_id} attaches the decision runner, not vLLM")
    if engine in ENDPOINT_ENGINES:
        raise ValueError(
            f"{model_id} is an {engine} model: it is reached over HTTP and never served by the lab"
        )
    if engine not in {"vllm", "jev"} or not card.get("attachable"):
        raise ValueError(
            "decision head not wired" if engine == "vllm-decision" else f"{model_id} is not attachable"
        )
    if not card.get("installed"):
        raise ValueError(f"{model_id} weights are not installed")
    settings = serve_settings(card.get("serve"), engine=engine)
    served_name = str(card.get("served_name") or ("jev-decision" if engine == "jev" else card["id"]))
    env = {
        "MODEL_DIR": str(card["local_dir"]),
        "SERVED_MODEL_NAME": served_name,
        "MAX_MODEL_LEN": str(settings["max_model_len"]),
        "GPU_MEMORY_UTILIZATION": str(settings["gpu_memory_utilization"]),
        "VLLM_EXTRA_ARGS": " ".join(
            settings["extra_args"]
            + (
                ["--enable-auto-tool-choice", f"--tool-call-parser={settings['tool_parser']}"]
                if settings.get("tool_parser")
                else []
            )
        ),
    }
    if engine == "jev":
        # jev-vllm serves the base chat model under its repo name beside the jev-decision LoRA.
        env["SERVED_CHAT_NAME"] = str(card.get("repo") or "autotrust/JEV-9B")
    return {
        "id": str(card["id"]),
        "engine": engine,
        "repo": str(card.get("repo") or ""),
        "local_dir": str(card["local_dir"]),
        "served_name": served_name,
        "compose": JEV_COMPOSE if engine == "jev" else GENERIC_COMPOSE,
        "serve": settings,
        "env": env,
    }


def _copy_repo_source(source: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for name in ("train.jsonl", "test.jsonl", "gold.jsonl"):
            src = source / name
            dest = dest_dir / name
            if src.exists() and (not dest.exists() or src.stat().st_mtime > dest.stat().st_mtime):
                shutil.copy2(src, dest)
        return
    dest_file = dest_dir / "data.jsonl"
    if not dest_file.exists() or source.stat().st_mtime > dest_file.stat().st_mtime:
        shutil.copy2(source, dest_file)


def dataset_by_id(
    dataset_id: str,
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
    materialize: bool = True,
) -> dict[str, Any]:
    for dataset in list_datasets(lab_root=lab_root, config_root=config_root, materialize=materialize):
        if dataset["id"] == dataset_id:
            return dataset
    raise KeyError(dataset_id)


def list_datasets(
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
    materialize: bool = True,
) -> list[dict[str, Any]]:
    lab = ensure_data_layout(lab_root or data_root())
    source_root = config_root or repo_root()
    out: list[dict[str, Any]] = []
    for path in sorted(datasets_config_dir(config_root).glob("*.yaml")):
        raw = load_yaml(path)
        rel_source = str(raw.get("source") or "")
        source = (source_root / rel_source).resolve() if rel_source else None
        local_name = str(raw.get("local_dir") or path.stem)
        dest_dir = lab / "datasets" / local_name
        dest_file = dest_dir / "data.jsonl"
        if materialize and str(raw.get("source") or "").startswith("generate:"):
            source_id = str(raw["source"])
            kind = source_id.split(":", 1)[1]
            if kind.startswith("rlcd-"):
                materialize_generated(source_id, dest_dir)
            elif kind in EVAL_SETS:
                materialize_eval(kind, dest_dir)
            else:
                materialize_arena(kind, dest_dir)
        elif (
            materialize and source and source.exists() and not str(raw.get("source") or "").startswith("hf:")
        ):
            _copy_repo_source(source, dest_dir)
        split_counts = {name: _count_jsonl(dest_dir / f"{name}.jsonl") for name in ("train", "test", "gold")}
        if any(split_counts.values()):
            rows = sum(split_counts.values())
            ready = split_counts["gold"] > 0
        else:
            rows = _count_jsonl(dest_file if dest_file.exists() else (source or dest_file))
            ready = dest_file.exists() and rows > 0
        out.append(
            {
                "id": raw.get("id") or path.stem,
                "name": raw.get("name") or path.stem,
                "task": raw.get("task"),
                "phase": raw.get("phase"),
                "license": raw.get("license"),
                "description": raw.get("description") or "",
                "source": raw.get("source") or rel_source,
                "local_dir": str(dest_dir),
                "rows": rows,
                "ready": ready,
                "splits": split_counts,
                "rows_expected": raw.get("rows_expected"),
                "config_path": str(path),
            }
        )
    # Generated vision-state datasets live in the user's lab data root rather than
    # the repository config tree. Their small card is the catalog entry.
    for card_path in sorted((lab / "datasets").glob("vision-*/card.json")):
        try:
            raw = json.loads(card_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict) or not str(raw.get("id", "")).startswith("vision-"):
            continue
        dest_dir = card_path.parent
        split_counts = {name: _count_jsonl(dest_dir / f"{name}.jsonl") for name in ("train", "test", "gold")}
        out.append(
            {
                "id": raw["id"],
                "name": raw.get("name") or raw["id"],
                "task": raw.get("task"),
                "phase": None,
                "license": raw.get("license"),
                "description": raw.get("description") or "Vision-generated structured state dataset",
                "source": raw.get("source"),
                "local_dir": str(dest_dir),
                "rows": sum(split_counts.values()),
                "ready": split_counts.get(str(raw.get("evaluation_split") or "gold"), 0) > 0,
                "splits": split_counts,
                "rows_expected": raw.get("rows"),
                "config_path": str(card_path),
                "prediction_only": bool(raw.get("prediction_only")),
            }
        )
    return out


def phase_board(
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
) -> list[dict[str, Any]]:
    root = config_root or repo_root()
    spec = load_yaml(root / "configs" / "phases.yaml")
    models = {m["id"]: m for m in list_models(lab_root=lab_root, config_root=root)}
    datasets = {d["id"]: d for d in list_datasets(lab_root=lab_root, config_root=root, materialize=True)}
    board: list[dict[str, Any]] = []
    for phase in spec.get("phases") or []:
        checks: list[dict[str, Any]] = []
        for req in phase.get("requires") or []:
            kind, _, ident = str(req).partition(":")
            if kind == "model":
                item = models.get(ident)
                ok = bool(item and item["status"] in {"installed", "base-ready", "adapter-ready"})
                # planned vision model is intentionally not a hard install
                if item and item["role"] == "planned":
                    ok = item["status"] == "installed"
                detail = item["status"] if item else "unknown model"
            elif kind == "dataset":
                item = datasets.get(ident)
                ok = bool(item and item["ready"])
                if item is None:
                    detail = "unknown dataset"
                elif item.get("splits") and any(item["splits"].values()):
                    splits = item["splits"]
                    detail = f"gold {splits.get('gold', 0)} · test {splits.get('test', 0)} · train {splits.get('train', 0)}"
                else:
                    detail = f"{item['rows']} rows"
            else:
                ok = False
                detail = f"unknown requirement {req}"
            checks.append({"requirement": req, "ok": ok, "detail": detail})
        ready = all(c["ok"] for c in checks) if checks else False
        if ready:
            state = "ready"
        else:
            state = "partial" if any(c["ok"] for c in checks) else "blocked"
        board.append(
            {
                "id": phase.get("id"),
                "name": phase.get("name"),
                "goal": phase.get("goal"),
                "state": state,
                "checks": checks,
            }
        )
    return board


class CatalogLockedError(PermissionError):
    """Weights or catalog entry is held by the current runtime lock."""


def _yaml_for_id(directory: Path, item_id: str) -> Path:
    for path in sorted(directory.glob("*.yaml")):
        raw = load_yaml(path)
        if str(raw.get("id") or path.stem) == item_id:
            return path
    raise KeyError(item_id)


def _model_is_locked(card: dict[str, Any], lock: dict[str, Any] | None) -> bool:
    if not lock:
        return False
    if str(lock.get("model_id") or "") == str(card.get("id") or ""):
        return True
    served = str(card.get("served_name") or "")
    if served and str(lock.get("served_name") or "") == served:
        return True
    local = str(card.get("local_dir") or "")
    model_dir = str(lock.get("model_dir") or "")
    if local and model_dir:
        try:
            return Path(model_dir).resolve() == Path(local).resolve()
        except OSError:
            return False
    return False


def delete_model(
    model_id: str,
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
    remove_catalog: bool = False,
    remove_weights: bool = True,
    preview: bool = False,
) -> dict[str, Any]:
    lab = ensure_data_layout(lab_root or data_root())
    configs = config_root or repo_root()
    card = model_by_id(model_id, lab_root=lab, config_root=configs)
    lock = read_lock_record(root=lab)
    if _model_is_locked(card, lock):
        raise CatalogLockedError(f"{model_id} is held by runtime.lock.json")
    if not remove_catalog and not remove_weights:
        raise ValueError("nothing to delete: set remove_weights or remove_catalog")
    paths: list[str] = []
    yaml_path = _yaml_for_id(models_config_dir(configs), model_id)
    yaml_path = assert_under(yaml_path, models_config_dir(configs))
    local = assert_under(Path(str(card["local_dir"])), lab / "models")
    adapter_name = None
    raw = load_yaml(yaml_path)
    if raw.get("adapter_dir"):
        adapter_name = str(raw["adapter_dir"])
    adapter = (lab / "adapters" / adapter_name) if adapter_name else None
    if remove_weights:
        if local.exists():
            paths.append(str(local))
        if adapter and adapter.exists():
            adapter = assert_under(adapter, lab / "adapters")
            paths.append(str(adapter))
    if remove_catalog:
        paths.append(str(yaml_path))
    if preview:
        return {"deleted": False, "preview": True, "paths": paths}
    if remove_weights:
        if local.exists():
            shutil.rmtree(local)
        if adapter and adapter.exists():
            shutil.rmtree(adapter)
    if remove_catalog:
        yaml_path.unlink()
    audit(
        "model.delete",
        lab_root=lab,
        model_id=model_id,
        remove_weights=remove_weights,
        remove_catalog=remove_catalog,
        paths=paths,
    )
    return {"deleted": True, "paths": paths}


def delete_dataset(
    dataset_id: str,
    *,
    lab_root: Path | None = None,
    config_root: Path | None = None,
    remove_catalog: bool = False,
    remove_local: bool = True,
    preview: bool = False,
) -> dict[str, Any]:
    lab = ensure_data_layout(lab_root or data_root())
    configs = config_root or repo_root()
    card = dataset_by_id(dataset_id, lab_root=lab, config_root=configs, materialize=False)
    if not remove_catalog and not remove_local:
        raise ValueError("nothing to delete: set remove_local or remove_catalog")
    yaml_path = assert_under(
        _yaml_for_id(datasets_config_dir(configs), dataset_id), datasets_config_dir(configs)
    )
    local = assert_under(Path(str(card["local_dir"])), lab / "datasets")
    paths: list[str] = []
    if remove_local and local.exists():
        paths.append(str(local))
    if remove_catalog:
        paths.append(str(yaml_path))
    if preview:
        return {"deleted": False, "preview": True, "paths": paths}
    if remove_local and local.exists():
        shutil.rmtree(local)
    if remove_catalog:
        yaml_path.unlink()
    audit(
        "dataset.delete",
        lab_root=lab,
        dataset_id=dataset_id,
        remove_local=remove_local,
        remove_catalog=remove_catalog,
        paths=paths,
    )
    return {"deleted": True, "paths": paths}
