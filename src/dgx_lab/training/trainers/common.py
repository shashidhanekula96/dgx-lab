"""The optimizer-step loop both real trainers share: accumulation, schedule, evals, early stop, best/last, stop/resume.

A trainer supplies the micro-batches of each epoch, a function that runs one micro-batch forward and backward, and
an evaluation. Everything a run reports through ``ctx`` is done here, so the Laya and LoRA runs read the same.
"""

from __future__ import annotations

import itertools
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dgx_lab.training import store
from dgx_lab.training.context import TrainContext

STATE_FILE = "state.pt"
BEST_FILE = "weights.pt"
SMOOTHING = 0.9  # lr range test: exponential smoothing of the loss
DIVERGED_X = 4.0  # lr range test: stop once the smoothed loss is this many times its minimum


def source_dir(ctx: TrainContext) -> Path:
    """The base model's weights folder. Any card works, including a tuned model's (``trained_from``)."""
    from dgx_lab.catalog import model_by_id

    return ctx.root / "models" / model_by_id(ctx.config["base_model"], lab_root=ctx.root)["local_dir"]


def make_optimizer(groups: list[dict[str, Any]], hyper: dict[str, Any]) -> Any:
    """``hyper.optimizer``: AdamW (betas 0.9 and ``adam_beta2``) or Adafactor at each param group's fixed ``lr``.

    Every group carries its own ``lr``. The defaults build exactly ``AdamW(groups, weight_decay=...)``.
    """
    import torch

    weight_decay = float(hyper["weight_decay"])
    if hyper.get("optimizer", "adamw") == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(
            groups,
            lr=float(groups[-1]["lr"]),
            weight_decay=weight_decay,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    return torch.optim.AdamW(
        groups, betas=(0.9, float(hyper.get("adam_beta2", 0.999))), weight_decay=weight_decay
    )


def lr_factor(step: int, total: int, warmup: int, kind: str) -> float:
    """Share of the way from the floor to the base learning rate at ``step`` (0-based optimizer steps)."""
    if step < warmup:
        return step / max(1, warmup)
    if kind == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    if kind == "linear":
        return 1.0 - progress
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def range_lr(step: int, steps: int, low: float, high: float) -> float:
    """lr range test: exponential from ``low`` at step 0 to ``high`` at step ``steps - 1``."""
    return low * (high / low) ** (min(step, steps - 1) / max(1, steps - 1))


def make_scheduler(
    optimizer: Any,
    total: int,
    hyper: dict[str, Any],
    *,
    eta_min: float = 0.0,
    lr_find: dict[str, Any] | None = None,
) -> Any:
    """LambdaLR with warmup and the configured decay. ``eta_min`` is an absolute floor, as in CosineAnnealingLR.

    ``lr_range`` (with the config's ``lr_find`` block) sweeps the last param group from ``lr_find_min`` to
    ``lr_find_max``; the other groups move by the same factor, so their configured ratio to it is kept.
    """
    import torch

    warmup = int(round(float(hyper["warmup_ratio"]) * total))
    kind = str(hyper["scheduler"])
    if kind == "lr_range":
        if lr_find is None:
            raise ValueError("the lr_range scheduler needs the lr_find settings")
        ref = float(optimizer.param_groups[-1]["lr"])
        steps, low, high = (
            int(lr_find["lr_find_steps"]),
            float(lr_find["lr_find_min"]),
            float(lr_find["lr_find_max"]),
        )
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: range_lr(step, steps, low, high) / ref
        )

    def for_group(base: float) -> Callable[[int], float]:
        floor = min(eta_min, base)
        return lambda step: (floor + (base - floor) * lr_factor(step, total, warmup, kind)) / base

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, [for_group(group["lr"]) for group in optimizer.param_groups]
    )


@dataclass
class EarlyStop:
    """Counts evaluations without a new best. ``patience`` 0 never stops."""

    patience: int
    bad: int = 0

    def update(self, improved: bool) -> bool:
        """Record one evaluation; True when training should end."""
        self.bad = 0 if improved else self.bad + 1
        return self.patience > 0 and self.bad >= self.patience


def improved(value: float | None, best: float | None, *, higher: bool, min_delta: float = 0.0) -> bool:
    """A new best: better than ``best`` by more than nothing and by at least ``min_delta``."""
    if value is None:
        return False
    if best is None:
        return True
    gain = value - best if higher else best - value
    return gain > 0 and gain >= min_delta


def smooth_losses(losses: list[float], beta: float = SMOOTHING) -> list[float]:
    """Exponential moving average with bias correction, so the first points are not pulled towards zero."""
    out, avg = [], 0.0
    for count, loss in enumerate(losses, 1):
        avg = beta * avg + (1 - beta) * loss
        out.append(avg / (1 - beta**count))
    return out


def diverged(smoothed: list[float]) -> bool:
    """The range test is over once the smoothed loss is ``DIVERGED_X`` times its (positive) minimum."""
    low = min(smoothed, default=0.0)
    return low > 0 and smoothed[-1] > DIVERGED_X * low


def suggest_lr(curve: list[list[float]], lr_min: float) -> float | None:
    """The rate in the middle of the steepest fall of the smoothed loss, at most a third of the rate at its lowest point. None when the loss never falls
    (the model is already fitted, or the range is too low or too high), so the page does not invent a value."""
    if len(curve) < 3:
        return None
    skip = len(curve) // 4  # the first losses settle on any rate; that fall says nothing about the rate
    lowest = min(range(skip, len(curve)), key=lambda i: curve[i][1])
    best, best_slope = None, 0.0
    width = max(2, len(curve) // 5)  # a fall over several steps, not one noisy neighbour pair
    for i in range(skip + width, lowest + 1):
        (lr0, l0), (lr1, l1) = curve[i - width], curve[i]
        if lr0 <= 0 or lr1 <= lr0:
            continue
        slope = (l1 - l0) / math.log(lr1 / lr0)
        if slope < best_slope:
            best, best_slope = math.sqrt(lr0 * lr1), slope
    if best is None or curve[skip][1] - curve[lowest][1] < 0.02 * abs(curve[skip][1]):
        return None
    return max(
        min(best, curve[lowest][0] / 3), lr_min
    )  # the steepest fall is close to the edge: stay a margin below it


def eval_due(step: int, steps_per_epoch: int, eval_every: int, total: int) -> bool:
    """``eval_every`` optimizer steps, or at each epoch end when it is 0. Always at the last step."""
    if step == total:
        return True
    if eval_every > 0:
        return step % eval_every == 0
    return step % steps_per_epoch == 0


def trainable_state(model: Any) -> dict[str, Any]:
    return {
        name: param.detach().to("cpu", copy=True)
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _save(obj: Any, path: Any) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state(generator: Any) -> dict[str, Any]:
    import torch

    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "generator": None if generator is None else generator.get_state(),
    }


def _set_rng_state(state: dict[str, Any], generator: Any) -> None:
    import torch

    torch.set_rng_state(state["cpu"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if generator is not None and state.get("generator") is not None:
        generator.set_state(state["generator"])


def _train_window(
    ctx: TrainContext,
    window: list[Any],
    epoch: int,
    micro_step: Callable[..., dict[str, Any]],
    optimizer: Any,
    scheduler: Any,
    params: list[Any],
    clip: float,
) -> dict[str, Any] | None:
    """One optimizer step over ``window``. None when a stop was asked first (nothing is applied then)."""
    import torch

    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    losses, rows, tokens = [], 0, 0
    for batch in window:
        if ctx.should_stop():
            return None
        out = micro_step(batch, epoch, window)
        losses.append(float(out["loss"]))
        rows += int(out["rows"])
        tokens += int(out.get("tokens") or 0)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, clip))
    lr = optimizer.param_groups[-1]["lr"]
    optimizer.step()
    scheduler.step()
    seconds = max(1e-6, time.monotonic() - started)
    return {
        "loss": sum(losses) / len(losses),
        "lr": lr,
        "grad_norm": round(grad_norm, 4),
        "rows_per_s": round(rows / seconds, 2),
        "tokens_per_s": round(tokens / seconds, 1) if tokens else None,
    }


def _log_step(ctx: TrainContext, step: int, steps_per_epoch: int, out: dict[str, Any]) -> None:
    ctx.log_step(
        step,
        step / steps_per_epoch,
        out["loss"],
        out["lr"],
        grad_norm=out["grad_norm"],
        rows_per_s=out["rows_per_s"],
        tokens_per_s=out["tokens_per_s"],
        **ctx.hardware(),
    )


def run_loop(
    ctx: TrainContext,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch_batches: Callable[[int], list[Any]],
    micro_step: Callable[[Any, int, list[Any]], dict[str, Any]],
    evaluate: Callable[[], tuple[float | None, float | None]],
    metric: str,
    generator: Any = None,
) -> dict[str, Any]:
    """Train every epoch of ``epoch_batches(epoch)`` in windows of ``grad_accum`` micro-batches.

    ``micro_step(batch, epoch, window)`` runs forward and backward and returns ``{"loss", "rows", "tokens"?}``.
    ``evaluate()`` returns ``(val_loss, val_score)`` on the validation rows. Returns ``{"stopped", "step",
    "early_stopped", "best_step", "stop_metric", "notes"}``; with ``save: best`` the model ends holding the best
    evaluation's weights. The best evaluation follows ``hyper.stop_metric`` and ``hyper.min_delta``: this loop
    decides it and writes it to the run status after ``ctx.log_eval``, replacing that method's lowest-loss pick.
    """
    import torch

    hyper = ctx.config["hyper"]
    grad_accum, epochs = int(hyper["grad_accum"]), int(hyper["epochs"])
    clip = float(hyper["grad_clip"]) or float("inf")
    keep_best = hyper["save"] == "best"
    stop_metric, min_delta = str(hyper.get("stop_metric", "val_loss")), float(hyper.get("min_delta", 0.0))
    params = [param for param in model.parameters() if param.requires_grad]
    steps_per_epoch = math.ceil(len(epoch_batches(0)) / grad_accum)
    total = steps_per_epoch * epochs
    ctx.set_total(total)
    stopper = EarlyStop(int(hyper["early_stop_patience"]))
    step, epoch0, window0 = 0, 0, 0
    best_dir = ctx.dir / "checkpoints" / "best"
    best = store.read_status(ctx.run_id, ctx.root).get("best") if ctx.resume else None
    notes: list[str] = []
    if ctx.resume:
        state = load_last(ctx, model, optimizer, scheduler, generator)
        step, epoch0, window0 = state["step"], state["epoch"], state["window"]
        stopper.bad = state["bad"]

    def save_last(epoch: int, window: int, rng: dict[str, Any]) -> None:
        state = {
            "weights": trainable_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "epoch": epoch,
            "window": window,
            "rng": rng,
            "bad": stopper.bad,
            "best": store.read_status(ctx.run_id, ctx.root).get("best"),
        }
        _save(state, ctx.checkpoint_dir("last") / STATE_FILE)
        ctx.add_checkpoint("last", step)

    def result(**changes: Any) -> dict[str, Any]:
        return {
            "stopped": False,
            "step": step,
            "early_stopped": False,
            "best_step": _best_step(ctx),
            "stop_metric": stop_metric,
            "notes": notes,
            **changes,
        }

    ctx.phase("training")
    early = False
    for epoch in range(epoch0, epochs):
        batches = epoch_batches(epoch)
        windows = [batches[i : i + grad_accum] for i in range(0, len(batches), grad_accum)]
        for w in range(window0 if epoch == epoch0 else 0, len(windows)):
            rng = _rng_state(generator)  # a stop inside this window resumes from here, with these draws
            out = _train_window(ctx, windows[w], epoch, micro_step, optimizer, scheduler, params, clip)
            if out is None:
                save_last(epoch, w, rng)
                return result(stopped=True)
            step += 1
            _log_step(ctx, step, steps_per_epoch, out)
            if not eval_due(step, steps_per_epoch, int(hyper["eval_every"]), total):
                continue
            ctx.phase("evaluating")
            val_loss, val_score = evaluate()
            ctx.log_eval(step, step / steps_per_epoch, val_loss=val_loss, val_score=val_score, metric=metric)
            if stop_metric == "val_score" and val_score is None:
                stop_metric = "val_loss"
                notes.append(
                    "This task has no validation score, so early stopping and the best checkpoint used "
                    "the validation loss."
                )
            value = val_score if stop_metric == "val_score" else val_loss
            better = improved(
                value,
                None if best is None else best.get(stop_metric),
                higher=stop_metric == "val_score",
                min_delta=min_delta,
            )
            if better:
                best = {
                    "step": step,
                    "epoch": round(step / steps_per_epoch, 4),
                    "val_loss": val_loss,
                    "val_score": val_score,
                }
            ctx.phase("evaluating", best=best)
            early = stopper.update(better)
            if better and keep_best:
                _save(trainable_state(model), ctx.checkpoint_dir("best") / BEST_FILE)
                ctx.add_checkpoint("best", step, best=True, val_loss=val_loss)
            nxt = (epoch, w + 1) if w + 1 < len(windows) else (epoch + 1, 0)
            save_last(*nxt, _rng_state(generator))  # an interrupted run resumes from its last evaluation
            ctx.phase("training")
            if early:
                break
        if early:
            break
    if keep_best and (best_dir / BEST_FILE).exists():
        load_weights(model, torch.load(best_dir / BEST_FILE, map_location="cpu"))
    # A finished run is never resumed; its optimizer state is several times the weights (5 GB for Laya)
    shutil.rmtree(ctx.dir / "checkpoints" / "last", ignore_errors=True)
    ctx.checkpoints = [item for item in ctx.checkpoints if item["name"] != "last"]
    if (ctx.config.get("after") or {}).get("keep_checkpoints") == "best":
        keep_best_checkpoint_only(ctx)
    return result(early_stopped=early)


def keep_best_checkpoint_only(ctx: TrainContext) -> list[str]:
    """``after.keep_checkpoints: best``: delete every checkpoint folder except ``best``. Returns the removed names.

    The finished weights live in the model (or adapter) folder, not here, so they are never touched.
    """
    folder = ctx.dir / "checkpoints"
    removed = (
        sorted(path.name for path in folder.iterdir() if path.is_dir() and path.name != "best")
        if folder.exists()
        else []
    )
    for name in removed:
        shutil.rmtree(folder / name, ignore_errors=True)
    ctx.checkpoints = [item for item in ctx.checkpoints if item["name"] == "best"]
    return removed


def run_lr_find(
    ctx: TrainContext,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch_batches: Callable[[int], list[Any]],
    micro_step: Callable[[Any, int, list[Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Learning-rate range test: ``lr_find_steps`` optimizer steps on the ``lr_range`` schedule, repeating epochs when
    the data runs out. No validation and no checkpoint. Ends early once the smoothed loss diverges.

    Returns ``{"stopped", "step", "notes", "lr_find": {"curve": [[lr, smoothed_loss], ...], "suggested_lr"}}``. A stop
    request ends it without a checkpoint: a range test is started again, not resumed.
    """
    hyper, find = ctx.config["hyper"], ctx.config["lr_find"]
    steps, grad_accum = int(find["lr_find_steps"]), int(hyper["grad_accum"])
    clip = float(hyper["grad_clip"]) or float("inf")
    params = [param for param in model.parameters() if param.requires_grad]
    steps_per_epoch = math.ceil(len(epoch_batches(0)) / grad_accum)
    ctx.set_total(steps)

    def windows() -> Iterator[tuple[int, list[Any]]]:
        for epoch in itertools.count():
            batches = epoch_batches(epoch)
            for i in range(0, len(batches), grad_accum):
                yield epoch, batches[i : i + grad_accum]

    ctx.phase("training")
    losses: list[float] = []
    curve: list[list[float]] = []
    step = 0
    nan_step: int | None = None
    if not epoch_batches(0):
        raise ValueError("There are no training batches to run a range test on.")
    for epoch, window in windows():
        out = _train_window(ctx, window, epoch, micro_step, optimizer, scheduler, params, clip)
        if out is None:
            return {"stopped": True, "step": step, "notes": [], "lr_find": None}
        step += 1
        _log_step(ctx, step, steps_per_epoch, out)
        if not math.isfinite(out["loss"]):  # the rate is already too high for the weights to survive
            nan_step = step
            break
        losses.append(out["loss"])
        smoothed = smooth_losses(losses)
        curve.append([float(out["lr"]), smoothed[-1]])
        if step >= steps or diverged(smoothed):
            break
    low = float(find["lr_find_min"])
    if not curve:
        raise ValueError(
            "The range test produced no usable steps: the loss was not a number from the first step. "
            "Lower the highest rate or check the data."
        )
    suggested = suggest_lr(curve, low)
    lowest = min(curve, key=lambda point: point[1])
    notes = [
        f"Range test: {step} steps from lr {low:g} to {curve[-1][0]:.3g}; the smoothed loss was lowest at lr "
        f"{lowest[0]:.3g}. "
        + (
            f"Suggested lr {suggested:.3g}."
            if suggested
            else "No suggestion: the loss did not fall clearly. A model that is already well fitted "
            "shows this; try a lower start, or train with the current rate."
        )
    ]
    if nan_step is not None:
        notes.append(f"Stopped at step {nan_step}: the loss became not-a-number at lr {curve[-1][0]:.3g}.")
    elif step < steps:
        notes.append(
            f"Stopped after {step} of {steps} steps: the smoothed loss rose past {DIVERGED_X:g}x its lowest value."
        )
    return {
        "stopped": False,
        "step": step,
        "notes": notes,
        "lr_find": {"curve": curve, "suggested_lr": suggested},
    }


def _best_step(ctx: TrainContext) -> int | None:
    best = store.read_status(ctx.run_id, ctx.root).get("best")
    return None if not best else int(best["step"])


def load_weights(model: Any, weights: dict[str, Any]) -> None:
    missing = set(weights) - {name for name, _ in model.named_parameters()}
    if missing:
        raise ValueError(f"checkpoint does not match the model ({len(missing)} unknown tensors)")
    model.load_state_dict(weights, strict=False)


def load_last(
    ctx: TrainContext, model: Any, optimizer: Any, scheduler: Any, generator: Any
) -> dict[str, Any]:
    """Restore a stopped run from ``checkpoints/last`` and put the run's best and checkpoint list back on ``ctx``."""
    import torch

    path = ctx.dir / "checkpoints" / "last" / STATE_FILE
    if not path.exists():
        raise ValueError("this run has no checkpoint to resume from; start a new run")
    state = torch.load(path, map_location="cpu", weights_only=False)
    load_weights(model, state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    _set_rng_state(state["rng"], generator)
    ctx.checkpoints = list((store.read_result(ctx.run_id, ctx.root) or {}).get("checkpoints") or [])
    return state


def refuse_existing(*paths: Any) -> None:
    """Finished weights never overwrite a folder that is already there (a base model, another run)."""
    for path in paths:
        if path is not None and path.exists():
            raise ValueError(f"{path} already exists; choose another name")
