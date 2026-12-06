"""Turn a finished training run into a model card, so Models, Run and Compare treat it like any other model."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from dgx_lab.audit import audit
from dgx_lab.catalog import _model_is_locked, _yaml_for_id, dataset_by_id, model_by_id, models_config_dir
from dgx_lab.jobs import active_job
from dgx_lab.model_cards import create_model_card
from dgx_lab.paths import assert_under
from dgx_lab.tracking import read_lock_record
from dgx_lab.training.context import TrainContext
from dgx_lab.training.store import read_config, read_result, read_status

CARD_ENGINES = {"vllm", "laya"}


def register(ctx: TrainContext, result: dict[str, Any]) -> str | None:
    """Write the card for ``result["model_dir"]``. Returns the new model id, or None when nothing was written."""
    model_dir = result.get("model_dir")
    if model_dir is None:
        return None
    cfg = ctx.config
    base = model_by_id(cfg["base_model"], lab_root=ctx.root)
    dataset = dataset_by_id(cfg["dataset_id"], lab_root=ctx.root, materialize=False)
    provenance = read_config(ctx.run_id, ctx.root).get("provenance") or {}
    how = "LoRA, merged into the base weights" if cfg["method"] == "lora" else "a full fine-tune"
    card = {
        "id": cfg["name"],
        "name": f"{base['name']} tuned ({cfg['name']})",
        "repo": base["repo"],
        "family": base.get("family"),
        "modality": base.get("modality") or "text",
        "role": "serve",
        "local_dir": cfg["name"],
        "dtype": base.get("dtype") or "bfloat16",
        "params_b": base.get("params_b"),
        "alignment": base.get("alignment"),
        "engine": base["engine"],
        "reasoning": bool(base.get("reasoning")),
        "served_name": cfg["name"],
        "license": base.get("license"),
        "tasks": [dataset["task"]],
        "notes": f"Fine-tuned from {base['id']} on {cfg['dataset_id']} train ({how}). Training run {ctx.run_id}.",
        "trained_from": {
            "base_model": base["id"],
            "run_id": ctx.run_id,
            "dataset_id": cfg["dataset_id"],
            "dataset_sha256": str((provenance.get("dataset_sha256") or {}).get("train") or ""),
            "method": cfg["method"],
        },
    }
    created = create_model_card(card, lab_root=ctx.root, engines=CARD_ENGINES)
    return str(created["id"])


def made_model(run_id: str, root: Path) -> dict[str, Any] | None:
    """``{id, name, paths, blocker}`` for the model this run registered, or None.

    Only a card whose ``trained_from.run_id`` is this run counts, so a base model or a model made elsewhere is never offered.
    ``paths`` are the card, the weights folder and the adapter (those that exist). ``blocker`` says why it cannot go now.
    """
    config = read_config(run_id, root)["config"]
    result = read_result(run_id, root) or {}
    model_id = result.get("model_id") or read_status(run_id, root).get("result_model_id")
    if not model_id or model_id == config["base_model"]:
        return None
    try:
        card = model_by_id(str(model_id), lab_root=root)
    except KeyError:
        return None
    if (card.get("trained_from") or {}).get("run_id") != run_id:
        return None
    directory = models_config_dir()
    local, adapter = Path(str(card["local_dir"])), result.get("adapter_dir")
    try:  # anything outside the lab's models and adapters folders is never offered
        paths = [_inside(_yaml_for_id(directory, card["id"]), directory)]
        if local.exists():
            paths.append(_inside(local, root / "models"))
        if adapter and Path(str(adapter)).exists():
            paths.append(_inside(Path(str(adapter)), root / "adapters"))
    except (KeyError, ValueError):
        return None
    return {
        "id": card["id"],
        "name": card["name"],
        "paths": [str(path) for path in paths],
        "blocker": _in_use(card, root),
    }


def _inside(path: Path, folder: Path) -> Path:
    """``path`` resolved, strictly inside ``folder`` (never the folder itself)."""
    resolved = assert_under(path, folder)
    if resolved == folder.resolve():
        raise ValueError(f"refusing to remove the whole folder {folder}")
    return resolved


def _in_use(card: dict[str, Any], root: Path) -> str | None:
    """Why the model cannot be deleted now (served or being scored), or None."""
    from dgx_lab.model_server import model_server_status
    from dgx_lab.pipeline import pipeline_progress

    model_id = card["id"]
    if model_server_status().get("model_id") == model_id or _model_is_locked(
        card, read_lock_record(root=root)
    ):
        return f"{model_id} is being served; stop it on Models first"
    scoring = pipeline_progress(root)
    sweep = active_job("pipeline")
    if (scoring.get("active") and scoring.get("model_id") == model_id) or (
        sweep and model_id in ((sweep.get("params") or {}).get("models") or [])
    ):
        return f"{model_id} is being scored; wait for the score to finish"
    return None


def delete_made_model(model: dict[str, Any], root: Path) -> list[str]:
    """Remove what ``made_model`` listed. Refuses while the model is in use."""
    if model["blocker"]:
        raise ValueError(model["blocker"])
    for item in model["paths"]:
        path = Path(item)
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    audit(
        "model.delete",
        lab_root=root,
        model_id=model["id"],
        remove_weights=True,
        remove_catalog=True,
        paths=model["paths"],
    )
    return list(model["paths"])
