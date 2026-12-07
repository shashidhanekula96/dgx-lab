"""Laya full fine-tune: the RLCD fit of ``laya_fit`` driven by a run config, with validation, early stopping,
best/last checkpoints and stop/resume. The defaults reproduce ``scripts/fit-laya``."""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

from dgx_lab.training import store
from dgx_lab.training.config import derived
from dgx_lab.training.context import TrainContext
from dgx_lab.training.data import load_training_rows
from dgx_lab.training.trainers.common import (
    make_optimizer,
    make_scheduler,
    refuse_existing,
    run_loop,
    run_lr_find,
    source_dir,
)

ETA_MIN = 1e-6  # the fit script's CosineAnnealingLR floor


def epoch_order(items: list[Any], epoch: int, seed: int) -> list[Any]:
    """Row order for ``epoch``. Each epoch reshuffles the previous one, as the fit script does (seed 1 gives 42, 43, ...)."""
    order = list(items)
    for past in range(epoch + 1):
        random.Random(seed + 41 + past).shuffle(order)
    return order


def val_metrics(logits: list[Any], labels: list[int]) -> tuple[float, float]:
    """Cross-entropy and accuracy of the choice logits against the reference option."""
    import torch

    losses, right = [], 0
    for row, label in zip(logits, labels, strict=False):
        scores = torch.as_tensor(row, dtype=torch.float32)
        losses.append(float(-torch.log_softmax(scores, -1)[label]))
        right += int(int(scores.argmax()) == label)
    return sum(losses) / max(1, len(losses)), right / max(1, len(labels))


def balanced_weights(answers: list[str | None]) -> dict[str, float]:
    """``class_weights: balanced``: one weight per label text, the inverse of its count among the training items.

    Laya's options are per row (option 2 is a different label from row to row), so a class is the reference label's
    text, not its option position. Scaled so the average weight over the training items is 1. Items without a label
    text (custom item builders) are left out and weigh 1.
    """
    counts = Counter(answer for answer in answers if answer is not None)
    total, classes = sum(counts.values()), len(counts)
    return {label: total / (classes * count) for label, count in counts.items()}


def encoder_layers(encoder: Any) -> list[Any]:
    """The encoder's stack of transformer blocks: its longest ModuleList named ``layer`` or ``layers``."""
    import torch

    stacks = [
        module
        for name, module in encoder.named_modules()
        if isinstance(module, torch.nn.ModuleList) and name.rsplit(".", 1)[-1] in ("layer", "layers")
    ]
    return list(max(stacks, key=len, default=[]))


def freeze_layers(model: Any, count: int) -> tuple[int, int]:
    """Freeze the embeddings and the first ``count`` encoder layers (``count`` at or past the layer count freezes the
    whole encoder: head only). Returns ``(trainable, total)`` parameter counts."""
    if count > 0:
        layers = encoder_layers(model.encoder)
        if count >= len(layers):
            frozen = [model.encoder]
        else:
            embeddings = [module for name, module in model.encoder.named_children() if "embed" in name]
            frozen = [*embeddings, *layers[:count]]
        for module in frozen:
            for param in module.parameters():
                param.requires_grad_(False)
    params = list(model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


def trainable_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Param groups with frozen parameters taken out, and groups left empty dropped."""
    out = [{**group, "params": [p for p in group["params"] if p.requires_grad]} for group in groups]
    return [group for group in out if group["params"]]


def train(ctx: TrainContext) -> dict[str, Any]:
    import torch

    from dgx_lab.laya_fit import (
        _save_checkpoint,
        calibrate,
        choice_items,
        choice_logits,
        collate_train_batch,
        holdout_indexes,
        load_model,
        load_source,
        noise_sigma,
        param_groups,
        rlcd_loss,
        unseen_calibration,
    )

    run = ctx.config
    hyper, knobs, seed = run["hyper"], run["laya"], int(run["data"]["seed"])
    lr_find = run.get("mode") == "lr_find"
    if not torch.cuda.is_available():
        raise ValueError("Laya fine-tune needs a CUDA device")
    source = source_dir(ctx)
    if not lr_find:  # a range test writes no model
        refuse_existing(ctx.model_dir)
    tok, cfg = load_source(source)
    item_cfg = {**cfg, "max_len": min(int(cfg["max_len"]), int(hyper["max_len"]))}
    rows, val_rows = load_training_rows(run, ctx.root, report_to=ctx.dir)
    items = choice_items(rows, tok, item_cfg)
    val_items = choice_items(val_rows, tok, item_cfg)
    if len(items) < 20 or not val_items:
        raise ValueError(
            f"{run['dataset_id']} gave {len(items)} training and {len(val_items)} validation choice rows"
        )
    calib_idx, train_idx = holdout_indexes(len(items), seed=seed, calib_max=int(knobs["calib_rows"]))
    train_items = [items[index] for index in train_idx]
    calib_all = [items[index] for index in calib_idx]
    calib_items = unseen_calibration(calib_all, train_items)
    if len(calib_items) < 10:
        raise ValueError(f"only {len(calib_items)} calibration rows are unseen in training")

    device = torch.device("cuda")
    autocast = hyper["precision"] == "bf16"
    torch.manual_seed(seed)
    model = load_model(cfg, source, device, checkpointing=bool(hyper["grad_checkpointing"]))
    notes: list[str] = []
    frozen = int(hyper.get("freeze_layers", 0))
    trainable, every = freeze_layers(model, frozen)
    notes.append(
        f"Trained {trainable:,} of {every:,} parameters ({100 * trainable / every:.2f}%)"
        + (f"; the embeddings and first {frozen} encoder layers were frozen." if frozen else ".")
    )
    groups = trainable_groups(param_groups(model, float(hyper["lr_encoder"]), float(hyper["lr_head"])))
    optimizer = make_optimizer(groups, hyper)
    total = int(run["lr_find"]["lr_find_steps"]) if lr_find else derived(run, len(train_items))["total_steps"]
    scheduler = make_scheduler(optimizer, total, hyper, eta_min=ETA_MIN, lr_find=run.get("lr_find"))
    generator = torch.Generator(device=device).manual_seed(seed)  # exploration noise: a seed reproduces a run
    micro, grad_accum, epochs = int(hyper["micro_batch"]), int(hyper["grad_accum"]), int(hyper["epochs"])
    smoothing = float(hyper.get("label_smoothing", 0.0))
    weights = (
        balanced_weights([item.get("answer") for item in train_items])
        if hyper.get("class_weights", "none") == "balanced"
        else None
    )
    if weights:
        notes.append(
            f"Balanced class weights from {min(weights.values()):.2f} to {max(weights.values()):.2f} "
            f"over {len(weights)} labels."
        )

    def epoch_batches(epoch: int) -> list[list[dict[str, Any]]]:
        order = epoch_order(train_items, epoch, seed)
        return [order[i : i + micro] for i in range(0, len(order), micro)]

    def micro_step(chunk: list[dict[str, Any]], epoch: int, _window: list[Any]) -> dict[str, Any]:
        sigma = noise_sigma(epoch, epochs, float(knobs["noise_start"]), float(knobs["noise_end"]))
        row_weights = (
            None
            if weights is None
            else torch.tensor([weights.get(item.get("answer"), 1.0) for item in chunk])
        )
        loss, _ce, _reward = rlcd_loss(
            model,
            collate_train_batch(chunk, tok.pad_token_id),
            device,
            sigma=sigma,
            group_size=int(knobs["group_size"]),
            generator=generator,
            autocast=autocast,
            label_smoothing=smoothing,
            class_weight=row_weights,
        )
        (loss / grad_accum).backward()
        return {"loss": float(loss.item()), "rows": len(chunk)}

    if lr_find:
        out = run_lr_find(
            ctx,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch_batches=epoch_batches,
            micro_step=micro_step,
        )
        if len(groups) > 1:
            notes.append(
                "The learning rates are the head's; the encoder moved with it at its configured ratio."
            )
        return {
            "stopped": out["stopped"],
            "model_dir": None,
            "adapter_dir": None,
            "metric": "loss",
            "notes": out["notes"] + notes,
            "lr_find": out["lr_find"],
        }

    def evaluate() -> tuple[float, float]:
        model.eval()
        logits = choice_logits(model, val_items, tok.pad_token_id, device, autocast=autocast)
        model.train()
        return val_metrics(logits, [int(item["label"]) for item in val_items])

    out = run_loop(
        ctx,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch_batches=epoch_batches,
        micro_step=micro_step,
        evaluate=evaluate,
        metric="accuracy",
        generator=generator,
    )
    if out["stopped"]:
        return {"stopped": True, "model_dir": None, "adapter_dir": None, "metric": "accuracy", "notes": []}

    ctx.phase("evaluating")
    temperature = calibrate(model, calib_items, tok.pad_token_id, cfg, device, autocast=autocast)
    ctx.phase("saving")
    _save_checkpoint(model, tok, cfg, ctx.model_dir, temperature=temperature, model_name=run["name"])
    summary = {
        "dataset_id": run["dataset_id"],
        "split": "train",
        "run_id": ctx.run_id,
        "items": len(items),
        "train_items": len(train_items),
        "val_items": len(val_items),
        "calib_items": len(calib_items),
        "calib_dropped_seen": len(calib_all) - len(calib_items),
        "epochs": epochs,
        "steps": out["step"],
        "best_step": out["best_step"],
        "temperature": temperature,
        "history": store.read_metrics(ctx.run_id, ctx.root)["evals"],
        "output_dir": str(ctx.model_dir),
    }
    (ctx.model_dir / "fit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    notes.insert(
        0,
        f"{len(train_items)} rows trained, {len(val_items)} validation rows, {len(calib_items)} rows held "
        f"out to fit the temperature ({temperature[0]:.2f}).",
    )
    if len(calib_all) > len(calib_items):
        notes.append(
            f"{len(calib_all) - len(calib_items)} calibration rows dropped: their prompt was trained on."
        )
    skipped = len(rows) + len(val_rows) - len(items) - len(val_items)
    if skipped:
        notes.append(f"{skipped} rows skipped: the reference is not one of the prompt's options.")
    notes.extend(out["notes"])
    watched = "validation score" if out["stop_metric"] == "val_score" else "validation loss"
    if out["early_stopped"]:
        notes.append(f"Stopped early at step {out['step']}: the {watched} stopped improving.")
    if hyper["save"] == "best" and out["best_step"] is not None:
        notes.append(f"Saved the weights from step {out['best_step']}, the best {watched}.")
    return {
        "stopped": False,
        "model_dir": ctx.model_dir,
        "adapter_dir": None,
        "metric": "accuracy",
        "notes": notes,
    }
