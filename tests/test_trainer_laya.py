# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Laya trainer: schedule, noise, early stop and stop/resume bookkeeping on CPU; the real fit is a live test."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from pipeline_helpers import make_dataset, model_cards  # noqa: E402

from dgx_lab.laya_fit import choice_ce, noise_sigma, param_groups  # noqa: E402
from dgx_lab.training import store  # noqa: E402
from dgx_lab.training.config import validate_config  # noqa: E402
from dgx_lab.training.context import TrainContext  # noqa: E402
from dgx_lab.training.trainers.common import (  # noqa: E402
    EarlyStop,
    diverged,
    eval_due,
    improved,
    lr_factor,
    make_optimizer,
    make_scheduler,
    range_lr,
    run_loop,
    run_lr_find,
    smooth_losses,
    source_dir,
    suggest_lr,
)
from dgx_lab.training.trainers.laya import (  # noqa: E402
    balanced_weights,
    epoch_order,
    freeze_layers,
    trainable_groups,
    val_metrics,
)

LAYA = {"engine": "laya", "params_b": 0.42}


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CPU path on every machine; a GPU is never touched (the live test below skips before this matters)."""
    if os.environ.get("DGX_LAB_LIVE") != "1":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _lrs(scheduler: Any, optimizer: Any, steps: int) -> list[float]:
    out: list[float] = []
    for _ in range(steps):
        out.extend(group["lr"] for group in optimizer.param_groups)
        optimizer.step()
        scheduler.step()
    return out


def test_default_schedule_is_the_fit_scripts_cosine() -> None:
    hyper = validate_config({"name": "x", "base_model": "laya", "dataset_id": "d"}, LAYA)["hyper"]
    weights = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]

    def optimizer() -> Any:
        return torch.optim.AdamW(
            [{"params": [weights[0]], "lr": 2.5e-5}, {"params": [weights[1]], "lr": 1e-4}]
        )

    ours, theirs = optimizer(), optimizer()
    mine = _lrs(make_scheduler(ours, 40, hyper, eta_min=1e-6), ours, 41)
    script = _lrs(torch.optim.lr_scheduler.CosineAnnealingLR(theirs, T_max=40, eta_min=1e-6), theirs, 41)
    assert mine == pytest.approx(script, rel=1e-6)


def test_warmup_and_decay_shapes() -> None:
    assert [lr_factor(s, 10, 2, "linear") for s in (0, 1, 2, 6, 10)] == pytest.approx([0, 0.5, 1, 0.5, 0])
    assert lr_factor(5, 10, 0, "constant") == 1.0
    assert lr_factor(5, 10, 0, "cosine") == pytest.approx(0.5)
    assert lr_factor(12, 10, 0, "cosine") == 0.0  # past the end stays at the floor


def test_noise_falls_linearly_over_epochs() -> None:
    assert [noise_sigma(e, 2) for e in range(2)] == pytest.approx([0.4, 0.1])
    assert [noise_sigma(e, 4, 0.8, 0.2) for e in range(4)] == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert noise_sigma(0, 1) == pytest.approx(0.4)


def test_epoch_order_matches_the_fit_scripts_in_place_shuffles() -> None:
    items = list(range(50))
    script = list(items)
    for epoch in range(3):
        random.Random(42 + epoch).shuffle(script)
        assert epoch_order(items, epoch, seed=1) == script


def test_early_stop_eval_due_and_val_metrics() -> None:
    stop = EarlyStop(2)
    assert [stop.update(x) for x in (True, False, True, False, False)] == [False, False, False, False, True]
    assert not any(EarlyStop(0).update(False) for _ in range(5))
    assert [s for s in range(1, 13) if eval_due(s, 4, 0, 12)] == [4, 8, 12]
    assert [s for s in range(1, 11) if eval_due(s, 4, 3, 10)] == [3, 6, 9, 10]
    loss, acc = val_metrics([[2.0, 0.0], [0.0, 0.0, 5.0]], [0, 1])
    assert acc == 0.5 and loss > 0


def _toy_run(root: Path, *, top: dict[str, Any] | None = None, **hyper: Any) -> TrainContext:
    raw = {
        "name": "toy",
        "base_model": "laya",
        "dataset_id": "d",
        "data": {"seed": 3},
        "hyper": {"epochs": 2, "micro_batch": 2, "grad_accum": 3, "eval_every": 2, **hyper},
        **(top or {}),
    }
    config = validate_config(raw, LAYA)
    return TrainContext(store.create(config, {}, root), config, root)


def _toy_fit(
    ctx: TrainContext,
    stop_at: int | None = None,
    scripted: list[tuple[float | None, float | None]] | None = None,
) -> tuple[dict[str, Any], Any]:
    """A linear model with seeded exploration noise, run through the shared loop. ``scripted`` replaces the
    evaluation with fixed ``(val_loss, val_score)`` results, one per evaluation."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    optimizer = make_optimizer([{"params": list(model.parameters()), "lr": 0.05}], ctx.config["hyper"])
    scheduler = make_scheduler(optimizer, 8, ctx.config["hyper"], lr_find=ctx.config.get("lr_find"))
    generator = torch.Generator().manual_seed(3)
    data = [(torch.full((4,), float(i % 5)), torch.tensor([float(i % 3)])) for i in range(22)]

    def micro_step(chunk: list[Any], epoch: int, window: list[Any]) -> dict[str, Any]:
        x = torch.stack([a for a, _ in chunk]) + torch.randn(len(chunk), 4, generator=generator) * 0.1
        loss = ((model(x) - torch.stack([b for _, b in chunk])) ** 2).mean()
        (loss / len(window)).backward()
        return {"loss": loss.item(), "rows": len(chunk)}

    def evaluate() -> tuple[float | None, float | None]:
        if scripted is not None:
            return scripted.pop(0)
        with torch.no_grad():
            return float(sum(((model(a) - b) ** 2).item() for a, b in data) / len(data)), None

    def log_step(step: int, *a: Any, **k: Any) -> None:
        TrainContext.log_step(ctx, step, *a, **k)
        if step == stop_at:
            ctx.request_stop()

    ctx.log_step = log_step  # type: ignore[method-assign]
    if ctx.config["mode"] == "lr_find":
        return run_lr_find(
            ctx,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            micro_step=micro_step,
            epoch_batches=lambda e: [data[i : i + 2] for i in range(0, len(data), 2)],
        ), model
    out = run_loop(
        ctx,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        metric="loss",
        generator=generator,
        epoch_batches=lambda e: [data[i : i + 2] for i in range(0, len(data), 2)][:: 1 if e % 2 else -1],
        micro_step=micro_step,
        evaluate=evaluate,
    )
    return out, model


def test_stop_and_resume_reproduce_an_uninterrupted_run(tmp_path: Path) -> None:
    whole, reference = _toy_fit(_toy_run(tmp_path))
    assert whole == {
        "stopped": False,
        "step": 8,
        "early_stopped": False,
        "best_step": whole["best_step"],
        "stop_metric": "val_loss",
        "notes": [],
    }

    ctx = _toy_run(tmp_path)
    stopped, _ = _toy_fit(ctx, stop_at=3)
    assert stopped["stopped"] and stopped["step"] == 3
    assert [(c["name"], c["step"]) for c in ctx.checkpoints] == [("last", 3)]
    store.update_status(ctx.run_id, tmp_path, state="cancelled")
    resumed_ctx = TrainContext(ctx.run_id, ctx.config, tmp_path, resume=True)
    resumed, model = _toy_fit(resumed_ctx)
    assert resumed["step"] == 8
    assert torch.equal(model.weight, reference.weight) and torch.equal(model.bias, reference.bias)
    steps = [line["step"] for line in store.read_metrics(ctx.run_id, tmp_path)["steps"]]
    assert steps == list(range(1, 9))


def test_early_stop_keeps_the_best_weights(tmp_path: Path) -> None:
    ctx = _toy_run(tmp_path, eval_every=1, early_stop_patience=1, save="best")
    torch.manual_seed(0)
    out, model = _toy_fit(ctx)
    evals = store.read_metrics(ctx.run_id, tmp_path)["evals"]
    best = min(evals, key=lambda e: e["val_loss"])
    assert out["best_step"] == best["step"]
    if out["early_stopped"]:
        assert evals[-1]["val_loss"] >= best["val_loss"] and out["step"] == evals[-1]["step"]
    data = [(torch.full((4,), float(i % 5)), torch.tensor([float(i % 3)])) for i in range(22)]
    with torch.no_grad():
        final = sum(((model(a) - b) ** 2).item() for a, b in data) / len(data)
    assert final == pytest.approx(best["val_loss"])


def test_optimizer_factory_defaults_are_todays_adamw() -> None:
    hyper = validate_config({"name": "x", "base_model": "laya", "dataset_id": "d"}, LAYA)["hyper"]

    def fit(make: Any) -> list[Any]:
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 2)
        opt = make([{"params": [model.weight], "lr": 1e-2}, {"params": [model.bias], "lr": 1e-1}])
        for _ in range(3):
            opt.zero_grad()
            model(torch.ones(4, 3)).pow(2).sum().backward()
            opt.step()
        return [model.weight.detach(), model.bias.detach()]

    ours = fit(lambda groups: make_optimizer(groups, hyper))
    today = fit(lambda groups: torch.optim.AdamW(groups, weight_decay=0.01))
    assert all(torch.equal(a, b) for a, b in zip(ours, today, strict=False))
    assert make_optimizer(
        [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-3}], {**hyper, "adam_beta2": 0.95}
    ).defaults["betas"] == (0.9, 0.95)


def test_adafactor_keeps_each_groups_lr_and_follows_the_scheduler() -> None:
    from transformers.optimization import Adafactor

    hyper = validate_config(
        {"name": "x", "base_model": "laya", "dataset_id": "d", "hyper": {"optimizer": "adafactor"}}, LAYA
    )["hyper"]
    model = torch.nn.Linear(3, 2)
    opt = make_optimizer(
        [{"params": [model.weight], "lr": 2.5e-5}, {"params": [model.bias], "lr": 1e-4}], hyper
    )
    assert isinstance(opt, Adafactor)
    assert (
        not opt.defaults["relative_step"]
        and not opt.defaults["scale_parameter"]
        and not opt.defaults["warmup_init"]
    )
    scheduler = make_scheduler(opt, 10, hyper, eta_min=1e-6)
    before = model.weight.detach().clone()
    model(torch.ones(4, 3)).pow(2).sum().backward()
    opt.step()
    scheduler.step()
    assert not torch.equal(before, model.weight)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx(
        [
            1e-6 + (2.5e-5 - 1e-6) * lr_factor(1, 10, 0, "cosine"),
            1e-6 + (1e-4 - 1e-6) * lr_factor(1, 10, 0, "cosine"),
        ]
    )


def test_lr_range_is_exponential_and_keeps_the_encoder_head_ratio() -> None:
    raw = {
        "name": "x",
        "base_model": "laya",
        "dataset_id": "d",
        "mode": "lr_find",
        "hyper": {"scheduler": "lr_range"},
        "lr_find": {"lr_find_steps": 20, "lr_find_min": 1e-6, "lr_find_max": 1e-2},
    }
    config = validate_config(raw, LAYA)
    weights = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    opt = make_optimizer(
        [{"params": [weights[0]], "lr": 2.5e-5}, {"params": [weights[1]], "lr": 1e-4}], config["hyper"]
    )
    lrs = _lrs(make_scheduler(opt, 20, config["hyper"], lr_find=config["lr_find"]), opt, 20)
    encoder, head = lrs[0::2], lrs[1::2]
    assert head[0] == pytest.approx(1e-6) and head[-1] == pytest.approx(1e-2)
    ratios = [b / a for a, b in zip(head, head[1:], strict=False)]
    assert ratios == pytest.approx([ratios[0]] * 19) and ratios[0] == pytest.approx(1e4 ** (1 / 19))
    assert [e / h for e, h in zip(encoder, head, strict=False)] == pytest.approx([0.25] * 20)
    assert range_lr(5, 1, 1e-6, 1e-2) == pytest.approx(1e-6)  # one step: just the start


def test_smoothing_divergence_and_suggestion() -> None:
    losses = [4.0, 2.0, 1.0, 3.0]
    avg, manual = 0.0, []
    for i, loss in enumerate(losses, 1):
        avg = 0.9 * avg + 0.1 * loss
        manual.append(avg / (1 - 0.9**i))
    assert smooth_losses(losses) == pytest.approx(manual)
    assert smooth_losses([2.0, 2.0, 2.0]) == pytest.approx(
        [2.0, 2.0, 2.0]
    )  # bias corrected from the first point
    assert not diverged([1.0, 0.5, 1.9]) and diverged([1.0, 0.5, 2.1])
    assert not diverged([-1.0, -2.0, 5.0])  # a minimum at or below zero never counts as diverging
    lrs = [10 ** (-7 + i / 2) for i in range(16)]  # 1e-7 .. about 3e-1, half a decade apart
    loss = [3.0, 2.9, 2.9, 2.8, 2.8, 2.7, 2.6, 2.0, 1.4, 1.0, 0.9, 0.9, 1.5, 4.0, 9.0, 9.0]
    got = suggest_lr([[lr, x] for lr, x in zip(lrs, loss, strict=False)], 1e-8)
    assert (
        got is not None and 1e-4 < got < lrs[10] / 3 + 1e-12
    )  # inside the fall, a margin below its lowest point
    assert (
        suggest_lr([[lr, 1.0 + i] for i, lr in enumerate(lrs)], 1e-8) is None
    )  # the loss never falls: no invented value
    assert suggest_lr([[lr, 1.0] for lr in lrs], 1e-8) is None  # flat (a fitted model)
    assert suggest_lr([[1e-5, 3.0], [1e-4, 1.0]], 1e-7) is None  # too short to say
    assert suggest_lr([], 1e-7) is None


def test_improved_respects_direction_and_min_delta() -> None:
    assert improved(0.5, None, higher=False) and not improved(None, 0.5, higher=False)
    assert improved(0.4, 0.5, higher=False) and not improved(0.5, 0.5, higher=False)
    assert not improved(0.45, 0.5, higher=False, min_delta=0.1) and improved(
        0.39, 0.5, higher=False, min_delta=0.1
    )
    assert improved(0.7, 0.6, higher=True) and not improved(0.65, 0.6, higher=True, min_delta=0.1)


def test_stop_metric_val_score_with_min_delta_drives_best_and_early_stop(tmp_path: Path) -> None:
    ctx = _toy_run(
        tmp_path, eval_every=1, early_stop_patience=2, save="best", stop_metric="val_score", min_delta=0.15
    )
    scripted = [(0.9, 0.5), (0.1, 0.6), (0.05, 0.55), (0.01, 0.8)]
    out, _ = _toy_fit(ctx, scripted=scripted)
    # step 1 is best; 0.6 is less than min_delta better and the lower losses do not count: patience runs out at step 3
    assert (
        out["early_stopped"]
        and out["step"] == 3
        and out["best_step"] == 1
        and out["stop_metric"] == "val_score"
    )
    best = store.read_status(ctx.run_id, tmp_path)["best"]
    assert best["step"] == 1 and best["val_score"] == 0.5
    assert [(c["name"], c["step"]) for c in ctx.checkpoints] == [("best", 1)]

    ctx = _toy_run(tmp_path, eval_every=1, early_stop_patience=1, stop_metric="val_loss", min_delta=0.2)
    out, _ = _toy_fit(ctx, scripted=[(1.0, None), (0.5, None), (0.4, None), (0.1, None)])
    assert out["early_stopped"] and out["step"] == 3 and out["best_step"] == 2


def test_val_score_falls_back_to_val_loss_when_the_task_has_no_score(tmp_path: Path) -> None:
    ctx = _toy_run(tmp_path, eval_every=1, stop_metric="val_score")
    out, _ = _toy_fit(ctx, scripted=[(1.0, None), (0.5, None), (0.7, None)] + [(0.9, None)] * 5)
    assert out["stop_metric"] == "val_loss" and out["best_step"] == 2
    assert len(out["notes"]) == 1 and "validation loss" in out["notes"][0]


def test_keep_checkpoints_best_removes_the_others(tmp_path: Path) -> None:
    ctx = _toy_run(tmp_path, save="best", top={"after": {"keep_checkpoints": "best"}})
    ctx.checkpoint_dir("step-2")
    ctx.add_checkpoint("step-2", 2)
    _toy_fit(ctx)
    assert sorted(p.name for p in (ctx.dir / "checkpoints").iterdir()) == ["best"]
    assert [c["name"] for c in ctx.checkpoints] == ["best"]

    ctx = _toy_run(tmp_path, save="best")  # keep_checkpoints all: nothing extra is removed
    ctx.checkpoint_dir("step-2")
    _toy_fit(ctx)
    assert sorted(p.name for p in (ctx.dir / "checkpoints").iterdir()) == ["best", "step-2"]


def test_lr_find_on_the_shared_loop_saves_nothing(tmp_path: Path) -> None:
    def ctx_for(high: float) -> TrainContext:
        return _toy_run(
            tmp_path,
            scheduler="lr_range",
            top={
                "mode": "lr_find",
                "lr_find": {"lr_find_steps": 30, "lr_find_min": 1e-4, "lr_find_max": high},
            },
        )

    ctx = ctx_for(1e-2)
    out, _ = _toy_fit(ctx)
    curve = out["lr_find"]["curve"]
    assert not out["stopped"] and out["step"] == 30 and len(curve) == 30
    assert curve[0][0] == pytest.approx(1e-4) and curve[-1][0] == pytest.approx(1e-2)
    assert out["lr_find"]["suggested_lr"] == suggest_lr(curve, 1e-4)
    metrics = store.read_metrics(ctx.run_id, tmp_path)
    assert [line["step"] for line in metrics["steps"]] == list(range(1, 31)) and not metrics["evals"]
    assert not (ctx.dir / "checkpoints").exists() and ctx.checkpoints == []

    ctx = ctx_for(
        1.0
    )  # a loss that falls, then blows up: the test ends once the smoothed loss passes 4x its low
    losses = iter([5.0, 4.0, 3.0, 2.0, 1.0] + [2.0**k for k in range(1, 30)])
    model = torch.nn.Linear(1, 1)
    optimizer = make_optimizer([{"params": list(model.parameters()), "lr": 1e-3}], ctx.config["hyper"])
    out = run_lr_find(
        ctx,
        model=model,
        optimizer=optimizer,
        epoch_batches=lambda e: [[1]] * 9,
        scheduler=make_scheduler(optimizer, 30, ctx.config["hyper"], lr_find=ctx.config["lr_find"]),
        micro_step=lambda *_: {"loss": next(losses), "rows": 1},
    )
    smoothed = [point[1] for point in out["lr_find"]["curve"]]
    assert out["step"] < 30 and diverged(smoothed) and not diverged(smoothed[:-1])
    assert "Stopped after" in out["notes"][-1]


def test_lr_find_survives_nan_and_refuses_empty_data(tmp_path: Path) -> None:
    ctx = _toy_run(
        tmp_path,
        scheduler="lr_range",
        top={"mode": "lr_find", "lr_find": {"lr_find_steps": 30, "lr_find_min": 1e-4, "lr_find_max": 1.0}},
    )
    model = torch.nn.Linear(1, 1)
    optimizer = make_optimizer([{"params": list(model.parameters()), "lr": 1e-3}], ctx.config["hyper"])
    scheduler = make_scheduler(optimizer, 30, ctx.config["hyper"], lr_find=ctx.config["lr_find"])
    losses = iter([5.0, 4.0, 3.0, 2.0, float("nan")] + [1.0] * 30)
    out = run_lr_find(
        ctx,
        model=model,
        optimizer=optimizer,
        epoch_batches=lambda e: [[1]] * 9,
        scheduler=scheduler,
        micro_step=lambda *_: {"loss": next(losses), "rows": 1},
    )
    assert out["step"] < 30 and "not-a-number" in out["notes"][-1]
    assert all(math.isfinite(point[1]) for point in out["lr_find"]["curve"])
    with pytest.raises(ValueError, match="no training batches"):
        run_lr_find(
            ctx,
            model=model,
            optimizer=optimizer,
            epoch_batches=lambda e: [],
            scheduler=scheduler,
            micro_step=lambda *_: {"loss": 1.0, "rows": 1},
        )
    with pytest.raises(ValueError, match="no usable steps"):
        run_lr_find(
            ctx,
            model=model,
            optimizer=optimizer,
            epoch_batches=lambda e: [[1]] * 9,
            scheduler=scheduler,
            micro_step=lambda *_: {"loss": float("nan"), "rows": 1},
        )


def test_choice_ce_label_smoothing_and_class_weights_match_torch() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 3)
    labels = torch.tensor([0, 2, 1, 2])
    target = torch.nn.functional.one_hot(labels, 3).float()
    full = torch.ones(4, 3, dtype=torch.bool)
    old = -(target * torch.log_softmax(logits.masked_fill(~full, -1e4), -1)).sum(-1).mean()
    assert torch.equal(choice_ce(logits, target, full), old)  # the defaults are the original formula
    smooth = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.1)
    assert float(choice_ce(logits, target, full, label_smoothing=0.1)) == pytest.approx(
        float(smooth), rel=1e-6
    )
    per_class = torch.tensor([1.0, 2.0, 0.5])
    weighted = torch.nn.functional.cross_entropy(logits, labels, weight=per_class)
    got = choice_ce(logits, target, full, class_weight=per_class[labels])
    assert float(got) == pytest.approx(float(weighted), rel=1e-6)

    mask = torch.tensor(
        [[True, True, False]]
    )  # a row with two options: smoothing spreads over those two only
    row = torch.tensor([[1.0, 0.0, 7.0]])
    logp = torch.log_softmax(torch.tensor([1.0, 0.0]), -1)
    manual = -(0.95 * logp[0] + 0.05 * logp[1])
    got = choice_ce(row, torch.tensor([[1.0, 0.0, 0.0]]), mask, label_smoothing=0.1)
    assert float(got) == pytest.approx(float(manual), rel=1e-6)


def test_balanced_weights_follow_the_label_text() -> None:
    weights = balanced_weights(["refund", "refund", "refund", "billing", None])
    assert weights == pytest.approx({"refund": 4 / 6, "billing": 2.0})
    assert (3 * weights["refund"] + weights["billing"]) / 4 == pytest.approx(
        1.0
    )  # mean 1 over the training items


class _StandIn(torch.nn.Module):
    """Laya's layout: a Hugging Face encoder under ``encoder`` and a head next to it."""

    def __init__(self) -> None:
        super().__init__()
        from transformers import ModernBertConfig, ModernBertModel

        config = ModernBertConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            cls_token_id=1,
            sep_token_id=2,
        )
        self.encoder = ModernBertModel(config)
        self.head = torch.nn.Linear(16, 1)


def test_freeze_layers_bookkeeping() -> None:
    pytest.importorskip("transformers")
    count = lambda module: sum(p.numel() for p in module.parameters())  # noqa: E731
    model = _StandIn()
    every = count(model)
    assert freeze_layers(model, 0) == (every, every)

    trainable, total = freeze_layers(model, 1)
    frozen = count(model.encoder.embeddings) + count(model.encoder.layers[0])
    assert total == every and trainable == every - frozen
    assert all(p.requires_grad for p in model.encoder.layers[1].parameters())
    assert all(p.requires_grad for p in model.encoder.final_norm.parameters())

    model = _StandIn()
    assert freeze_layers(model, 64) == (count(model.head), every)  # past the layer count: head only
    groups = trainable_groups(param_groups(model, 2.5e-5, 1e-4))
    assert len(groups) == 1 and groups[0]["lr"] == 1e-4 and len(groups[0]["params"]) == 2
    hyper = validate_config({"name": "x", "base_model": "laya", "dataset_id": "d"}, LAYA)["hyper"]
    optimizer = make_optimizer(groups, hyper)
    assert sum(p.numel() for g in optimizer.param_groups for p in g["params"]) == count(model.head)


def test_a_tuned_laya_card_is_a_base_and_the_chain_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dgx_lab.catalog import model_by_id
    from dgx_lab.training.register import register

    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize")
    model_cards(tmp_path, monkeypatch)

    def ctx_for(name: str, base: str) -> TrainContext:
        config = validate_config(
            {"name": name, "base_model": base, "dataset_id": "tickets"}, model_by_id(base, lab_root=root)
        )
        return TrainContext(store.create(config, {}, root), config, root)

    first = ctx_for("laya-tuned", "laya")
    assert register(first, {"model_dir": first.model_dir}) == "laya-tuned"
    second = ctx_for("laya-tuned-2", "laya-tuned")
    assert second.config["trainer"] == "laya"
    assert source_dir(second) == root / "models" / "laya-tuned"
    assert register(second, {"model_dir": second.model_dir}) == "laya-tuned-2"
    card = model_by_id("laya-tuned-2", lab_root=root)
    assert (
        card["trained_from"]["base_model"] == "laya-tuned" and card["trained_from"]["run_id"] == second.run_id
    )
    assert model_by_id("laya-tuned", lab_root=root)["trained_from"]["base_model"] == "laya"


LAYA_DIR = Path(os.environ.get("DGX_LAB_ROOT", Path.home() / "dgx-lab")) / "models" / "laya"


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("DGX_LAB_LIVE") != "1"
    or not (LAYA_DIR / "model.safetensors").exists()
    or not torch.cuda.is_available(),
    reason="set DGX_LAB_LIVE=1 with the Laya weights and a GPU to run the real fit",
)
def test_live_laya_fit_through_the_worker() -> None:
    """A short real fit on bitext-category; the weights, card and run folder are removed afterwards."""
    import shutil

    from dgx_lab.catalog import model_by_id, models_config_dir
    from dgx_lab.training import worker

    root = LAYA_DIR.parent.parent
    raw = {
        "name": "zz-laya-live",
        "base_model": "laya",
        "dataset_id": "bitext-category",
        "data": {"limit": 300},
        "hyper": {"epochs": 1},
    }
    run_id = store.create(validate_config(raw, model_by_id("laya", lab_root=root)), {}, root)
    try:
        assert worker.run(store.run_path(run_id, root)) == 0
        status = store.read_status(run_id, root)
        assert status["state"] == "succeeded", status
        evals = store.read_metrics(run_id, root)["evals"]
        assert evals and evals[-1]["val_score"] > 0.5
        assert (root / "models" / "zz-laya-live" / "fit.json").exists()
    finally:
        shutil.rmtree(root / "models" / "zz-laya-live", ignore_errors=True)
        shutil.rmtree(store.run_path(run_id, root), ignore_errors=True)
        (models_config_dir() / "zz-laya-live.yaml").unlink(missing_ok=True)
