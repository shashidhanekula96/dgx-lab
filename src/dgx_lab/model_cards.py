# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Create and edit open-source model cards from the UI: ``configs/models/<id>.yaml``."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from dgx_lab.audit import audit
from dgx_lab.catalog import (
    CatalogLockedError,
    _model_is_locked,
    _yaml_for_id,
    model_by_id,
    models_config_dir,
    serve_settings,
)
from dgx_lab.paths import assert_under, data_root, ensure_data_layout, load_yaml
from dgx_lab.settings import SETTINGS_ENGINES, validate_defaults
from dgx_lab.tracking import read_lock_record

MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
LOCAL_DIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
SERVED_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+ -]{0,63}$")
TASKS = {
    "smoke",
    "categorize",
    "route",
    "extract",
    "summarize",
    "probability",
    "instruct",
    "toolcall",
    "decide",
    "rag",
    "generate",
    "expert",
}
DTYPES = {"auto", "bfloat16", "float16", "float32", "fp8"}
UI_ENGINES = {"vllm", "ollama", "openai"}
ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
ENDPOINT_KEYS = {"base_url", "model", "api_key_env", "allow_remote", "insecure_http", "server"}
# Fields the form edits. Anything else already on a card (play, campaign, phase, ...) is kept on update.
EDITABLE = (
    "id",
    "name",
    "repo",
    "family",
    "modality",
    "role",
    "local_dir",
    "dtype",
    "params_b",
    "alignment",
    "engine",
    "reasoning",
    "served_name",
    "license",
    "tasks",
    "revision",
    "notes",
    "serve",
    "trained_from",
    "endpoint",
)
TRAINED_FROM_KEYS = ("base_model", "run_id", "dataset_id", "dataset_sha256", "method")


def _text(card: dict[str, Any], key: str, limit: int, *, required: bool = False) -> str | None:
    value = card.get(key)
    if value is None or value == "":
        if required:
            raise ValueError(f"{key} is required")
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    value = value.strip()
    if len(value) > limit or "\x00" in value:
        raise ValueError(f"{key} must be at most {limit} characters")
    return value


def _match(
    card: dict[str, Any], key: str, pattern: re.Pattern[str], hint: str, *, required: bool = False
) -> str | None:
    value = _text(card, key, 200, required=required)
    if value is not None and not pattern.match(value):
        raise ValueError(f"{key} must look like {hint}")
    return value


def validate_endpoint(block: Any, *, engine: str) -> dict[str, Any] | None:
    """The ``endpoint:`` block of an ollama/openai card. Keys live in env vars, never on the card."""
    if engine not in {"ollama", "openai"}:
        if block not in (None, {}):
            raise ValueError("only ollama and openai models take an endpoint block")
        return None
    if block is None:
        block = {}
    if not isinstance(block, dict):
        raise ValueError("endpoint must be a mapping")
    if "api_key" in block or "key" in block:
        raise ValueError(
            "do not put API keys on a card: set endpoint.api_key_env to the name of an environment variable"
        )
    unknown = set(block) - ENDPOINT_KEYS
    if unknown:
        raise ValueError(f"unknown endpoint fields: {', '.join(sorted(unknown))}")
    out: dict[str, Any] = {}
    base_url = _text(block, "base_url", 300)
    if base_url:
        if not re.match(r"^https?://[^\s/]+", base_url):
            raise ValueError("endpoint.base_url must be an http(s) URL")
        out["base_url"] = base_url.rstrip("/")
    elif engine == "openai":
        raise ValueError("endpoint.base_url is required for an openai engine model")
    model = _match(block, "model", SERVED_NAME_RE, "the model name the server expects, e.g. qwen3:8b")
    if model:
        out["model"] = model
    env_name = _match(block, "api_key_env", ENV_NAME_RE, "an environment variable name like OPENAI_API_KEY")
    if env_name:
        out["api_key_env"] = env_name
    for flag in ("allow_remote", "insecure_http"):
        if flag in block:
            if not isinstance(block[flag], bool):
                raise ValueError(f"endpoint.{flag} must be true or false")
            out[flag] = block[flag]
    server = _text(block, "server", 16)
    if server:
        if server not in {"vllm", "openai", "other"}:
            raise ValueError("endpoint.server must be vllm, openai or other")
        out["server"] = server
    # Fail on save, not on the first run: the same policy the runner applies.
    from dgx_lab.endpoints import check_url

    if out.get("base_url"):
        check_url(
            out["base_url"],
            allow_remote=bool(out.get("allow_remote")),
            insecure_http=bool(out.get("insecure_http")),
        )
    return out


def validate_card(card: dict[str, Any], *, engines: set[str] = UI_ENGINES) -> dict[str, Any]:
    """Normalized card in YAML key order. Raises ValueError on anything off-contract."""
    if not isinstance(card, dict):
        raise ValueError("card must be a mapping")
    unknown = set(card) - set(EDITABLE)
    if unknown:
        raise ValueError(f"unknown model card fields: {', '.join(sorted(unknown))}")
    model_id = _match(card, "id", MODEL_ID_RE, "qwen3-8b (lowercase, digits, _ or -)", required=True)
    assert model_id is not None
    engine = _text(card, "engine", 32) or "vllm"
    if engine not in engines:
        raise ValueError(f"engine must be one of: {', '.join(sorted(engines))}")
    role = _text(card, "role", 16) or "serve"
    if role != "serve":
        raise ValueError("role must be serve")
    out: dict[str, Any] = {
        "id": model_id,
        "name": _text(card, "name", 120, required=True),
        "repo": _match(card, "repo", REPO_RE, "org/name", required=engine not in {"ollama", "openai"}),
        "family": _match(card, "family", LABEL_RE, "a short label"),
        "modality": _text(card, "modality", 16) or "text",
        "role": role,
        "local_dir": _match(card, "local_dir", LOCAL_DIR_RE, "a folder name under models/") or model_id,
        "dtype": _text(card, "dtype", 16) or "bfloat16",
        "params_b": card.get("params_b"),
        "alignment": _match(card, "alignment", LABEL_RE, "a short label"),
        "engine": engine,
        "reasoning": card.get("reasoning", False),
        "served_name": _match(card, "served_name", SERVED_NAME_RE, "a served model name") or model_id,
        "license": _match(card, "license", LABEL_RE, "apache-2.0"),
        "tasks": card.get("tasks") or [],
        "revision": _match(card, "revision", REVISION_RE, "a 40-character commit sha"),
        "notes": _text(card, "notes", 2000),
    }
    if out["modality"] not in {"text", "vision"}:
        raise ValueError("modality must be text or vision")
    if out["dtype"] not in DTYPES:
        raise ValueError(f"dtype must be one of: {', '.join(sorted(DTYPES))}")
    params = out["params_b"]
    if params is not None:
        if isinstance(params, bool) or not isinstance(params, (int, float)) or not 0 < float(params) <= 2000:
            raise ValueError("params_b must be a number of billions between 0 and 2000")
        out["params_b"] = float(params)
    if not isinstance(out["reasoning"], bool):
        raise ValueError("reasoning must be true or false")
    tasks = out["tasks"]
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise ValueError("tasks must be a list of task names")
    bad = sorted(set(tasks) - TASKS)
    if bad:
        raise ValueError(f"unknown tasks: {', '.join(bad)}")
    out["tasks"] = list(dict.fromkeys(tasks))
    if card.get("serve") not in (None, {}):
        if engine in {"ollama", "openai"}:
            raise ValueError("serve settings apply to vllm models only")
        out["serve"] = serve_settings(card["serve"], engine=engine)
    endpoint = validate_endpoint(card.get("endpoint"), engine=engine)
    if endpoint is not None:
        out["endpoint"] = endpoint
    trained = card.get("trained_from")
    if trained is not None:
        if (
            not isinstance(trained, dict)
            or set(trained) - set(TRAINED_FROM_KEYS)
            or not all(isinstance(value, str) for value in trained.values())
        ):
            raise ValueError(f"trained_from must map {', '.join(TRAINED_FROM_KEYS)} to text")
        out["trained_from"] = dict(trained)
    return {key: value for key, value in out.items() if value is not None}


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, path)


def _clashes(card: dict[str, Any], directory: Path, *, skip: Path | None = None) -> None:
    for path in sorted(directory.glob("*.yaml")):
        if skip is not None and path.resolve() == skip.resolve():
            continue
        raw = load_yaml(path)
        other = str(raw.get("id") or path.stem)
        if other == card["id"] or path.stem == card["id"]:
            raise FileExistsError(f"model {card['id']} already exists: {path.name}")
        if str(raw.get("local_dir") or path.stem) == card["local_dir"]:
            raise ValueError(f"local_dir {card['local_dir']} is already used by {other}")
        if str(raw.get("served_name") or other) == card["served_name"]:
            raise ValueError(f"served_name {card['served_name']} is already used by {other}")


def create_model_card(
    card: dict[str, Any],
    *,
    config_root: Path | None = None,
    lab_root: Path | None = None,
    engines: set[str] = UI_ENGINES,
) -> dict[str, Any]:
    """Write a new card. Refuses to overwrite an existing id, local_dir or served name."""
    clean = validate_card(card, engines=engines)
    directory = models_config_dir(config_root)
    directory.mkdir(parents=True, exist_ok=True)
    path = assert_under(directory / f"{clean['id']}.yaml", directory)
    if path.exists():
        raise FileExistsError(f"model {clean['id']} already exists: {path.name}")
    _clashes(clean, directory)
    _write_yaml(path, clean)
    lab = ensure_data_layout(lab_root or data_root())
    audit("model.create", lab_root=lab, model_id=clean["id"], repo=clean["repo"], card=clean)
    return model_by_id(clean["id"], lab_root=lab, config_root=config_root)


def update_model_card(
    model_id: str,
    card: dict[str, Any],
    *,
    config_root: Path | None = None,
    lab_root: Path | None = None,
) -> dict[str, Any]:
    """Replace the editable fields of an existing card. Refuses the runtime-locked model."""
    if not MODEL_ID_RE.match(model_id or ""):
        raise ValueError("bad model id")
    lab = ensure_data_layout(lab_root or data_root())
    directory = models_config_dir(config_root)
    path = assert_under(_yaml_for_id(directory, model_id), directory)
    current = model_by_id(model_id, lab_root=lab, config_root=config_root)
    if _model_is_locked(current, read_lock_record(root=lab)):
        raise CatalogLockedError(f"{model_id} is held by runtime.lock.json")
    body = dict(card)
    if body.setdefault("id", model_id) != model_id:
        raise ValueError("a model id cannot be changed; create a new card instead")
    raw = load_yaml(path)
    engine = str(raw.get("engine") or "vllm")
    clean = validate_card(body, engines=UI_ENGINES | {engine})
    _clashes(clean, directory, skip=path)
    merged = {key: value for key, value in raw.items() if key not in EDITABLE}
    merged = {**clean, **merged}
    _write_yaml(path, merged)
    changed = sorted(key for key in set(raw) | set(merged) if raw.get(key) != merged.get(key))
    audit("model.update", lab_root=lab, model_id=model_id, changed=changed, card=clean)
    return model_by_id(model_id, lab_root=lab, config_root=config_root)


def update_model_settings(
    model_id: str,
    settings: dict[str, Any],
    *,
    config_root: Path | None = None,
    lab_root: Path | None = None,
) -> dict[str, Any]:
    """Replace a card's ``defaults:`` block. Run defaults are not the locked identity, so the runtime lock allows it."""
    if not MODEL_ID_RE.match(model_id or ""):
        raise ValueError("bad model id")
    lab = ensure_data_layout(lab_root or data_root())
    directory = models_config_dir(config_root)
    path = assert_under(_yaml_for_id(directory, model_id), directory)
    current = model_by_id(model_id, lab_root=lab, config_root=config_root)
    if current["engine"] not in SETTINGS_ENGINES:
        raise ValueError(f"{model_id} is a {current['engine']} model: only chat models take run settings")
    clean = validate_defaults(settings)
    _write_yaml(path, {**load_yaml(path), "defaults": clean})
    audit("model.settings", lab_root=lab, model_id=model_id, before=current["defaults"], defaults=clean)
    return model_by_id(model_id, lab_root=lab, config_root=config_root)
