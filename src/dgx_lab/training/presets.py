"""Saved training settings: the parts of a config worth reusing (hyper, laya, lora, data recipe, extra datasets, after)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.tracking import read_json, write_json
from dgx_lab.training import store
from dgx_lab.training.config import DEFAULTS, _after, _block, _extra_datasets, _recipe

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_BLOCKS = {
    "hyper": {**DEFAULTS["laya"]["hyper"], **DEFAULTS["lora"]["hyper"]},
    "laya": DEFAULTS["laya"]["laya"],
    "lora": DEFAULTS["lora"]["lora"],
}


def presets_dir(root: Path | None = None) -> Path:
    path = store.training_dir(root) / "presets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(preset_id: str, lab: Path) -> Path:
    if not SLUG_RE.match(preset_id):
        raise ValueError(f"Invalid preset id: {preset_id}")
    return presets_dir(lab) / f"{preset_id}.json"


def settings_from(config: Any) -> dict[str, Any]:
    """Only the reusable parts of ``config``, each checked lightly. Raises ValueError for unknown keys or bad values."""
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    settings: dict[str, Any] = {}
    for name, defaults in _BLOCKS.items():
        raw = config.get(name)
        if raw:
            if not isinstance(raw, dict):
                raise ValueError(f"{name} must be an object")
            unknown = sorted(set(raw) - set(defaults))
            if unknown:
                raise ValueError(f"unknown {name} setting: {', '.join(unknown)}")
            settings[name] = _block(raw, {key: defaults[key] for key in raw}, name)
    data = config.get("data") if isinstance(config.get("data"), dict) else {}
    recipe = data.get("recipe")
    if recipe:
        _recipe(recipe)  # checks keys and values
        settings["data"] = {"recipe": dict(recipe)}
    if data.get("extra_datasets"):
        settings["data"] = {
            **settings.get("data", {}),
            "extra_datasets": _extra_datasets(data["extra_datasets"], ""),
        }
    if config.get("after"):
        _after(config["after"])
        settings["after"] = dict(config["after"])
    if not settings:
        raise ValueError("nothing to save: set hyper, laya, lora, data.recipe, data.extra_datasets or after")
    return settings


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:56] or "preset"


def create(name: str, description: str, config: Any, root: Path | None = None) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    name = str(name or "").strip()
    if not name:
        raise ValueError("a preset needs a name")
    settings = settings_from(config)
    base, preset_id, n = _slug(name), _slug(name), 2
    while _path(preset_id, lab).exists():
        preset_id, n = f"{base}-{n}", n + 1
    preset = {
        "id": preset_id,
        "name": name,
        "description": str(description or ""),
        "created_at": store.now(),
        "settings": settings,
    }
    write_json(_path(preset_id, lab), preset)
    return preset


def get(preset_id: str, root: Path | None = None) -> dict[str, Any]:
    path = _path(preset_id, ensure_data_layout(root or data_root()))
    if not path.exists():
        raise FileNotFoundError(f"Unknown preset: {preset_id}")
    return read_json(path)


def list_presets(root: Path | None = None) -> list[dict[str, Any]]:
    lab = ensure_data_layout(root or data_root())
    items = [read_json(path) for path in presets_dir(lab).glob("*.json")]
    return sorted(
        ({key: item.get(key) for key in ("id", "name", "description", "created_at")} for item in items),
        key=lambda item: str(item["created_at"]),
        reverse=True,
    )


def delete(preset_id: str, root: Path | None = None) -> dict[str, Any]:
    get(preset_id, root)
    _path(preset_id, ensure_data_layout(root or data_root())).unlink()
    return {"deleted": True}
