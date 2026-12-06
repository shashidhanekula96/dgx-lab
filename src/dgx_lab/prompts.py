# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Prompt templates in ``configs/prompts/<id>.yaml`` that re-render dataset rows at score time."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml

from dgx_lab.corpus import assert_dataset_id
from dgx_lab.experiments import repo_root
from dgx_lab.model_cards import TASKS
from dgx_lab.paths import load_yaml

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def prompts_dir(config_root: Path | None = None) -> Path:
    return (config_root or repo_root()) / "configs" / "prompts"


def _path(prompt_id: str, config_root: Path | None = None) -> Path:
    return prompts_dir(config_root) / f"{assert_dataset_id(prompt_id)}.yaml"


def validate_prompt(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Prompt template must be a mapping")
    prompt_id = assert_dataset_id(str(raw.get("id") or ""))
    task = str(raw.get("task") or "")
    if not task:
        raise ValueError("task is required")
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    system = raw.get("system") or ""
    user = raw.get("user") or ""
    if not isinstance(system, str) or not isinstance(user, str):
        raise ValueError("system and user must be strings")
    if not user.strip():
        raise ValueError("user is required")
    return {"id": prompt_id, "task": task, "system": system, "user": user}


def list_prompts(task: str | None = None, config_root: Path | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in sorted(prompts_dir(config_root).glob("*.yaml")):
        try:
            card = validate_prompt(load_yaml(path))
        except ValueError:
            continue
        if task is None or card["task"] == task:
            out.append({**card, "prompt_sha": prompt_sha(card)})
    return out


def get_prompt(prompt_id: str, config_root: Path | None = None) -> dict[str, Any]:
    path = _path(prompt_id, config_root)
    if not path.exists():
        raise FileNotFoundError(f"Unknown prompt template: {prompt_id}")
    card = validate_prompt(load_yaml(path))
    return {**card, "prompt_sha": prompt_sha(card)}


def save_prompt(
    raw: dict[str, Any], config_root: Path | None = None, *, overwrite: bool = True
) -> dict[str, Any]:
    card = validate_prompt(raw)
    path = _path(card["id"], config_root)
    if path.exists() and not overwrite:
        raise ValueError(f"Prompt template already exists: {card['id']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {**card, "prompt_sha": prompt_sha(card)}


def delete_prompt(prompt_id: str, config_root: Path | None = None) -> dict[str, Any]:
    path = _path(prompt_id, config_root)
    if not path.exists():
        raise FileNotFoundError(f"Unknown prompt template: {prompt_id}")
    path.unlink()
    return {"deleted": True, "id": prompt_id}


def prompt_sha(card: dict[str, Any]) -> str:
    text = str(card.get("system") or "") + "\n\0\n" + str(card.get("user") or "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _original_input(row: dict[str, Any]) -> str:
    for message in row.get("messages") or []:
        if isinstance(message, dict) and message.get("role", "user") == "user":
            return str(message.get("content") or "")
    return str(row.get("prompt") or "")


def render_values(row: dict[str, Any]) -> dict[str, str]:
    fields = row.get("fields")
    values = {str(k): str(v) for k, v in fields.items() if v is not None} if isinstance(fields, dict) else {}
    values.setdefault("input", _original_input(row))
    return values


def fill(template: str, values: dict[str, str]) -> str:
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def render(card: dict[str, Any], row: dict[str, Any]) -> list[dict[str, str]]:
    """Chat messages for one row. Unknown placeholders stay as written."""
    values = render_values(row)
    messages: list[dict[str, str]] = []
    system = fill(str(card.get("system") or ""), values)
    if system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": fill(str(card["user"]), values)})
    return messages
