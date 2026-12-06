"""A fake trainer that emits a believable loss curve in a second or two. Tests and the UI e2e use it.

Enabled only when ``DGX_LAB_TRAINER_STUB=1``. It writes no model; ``register`` is skipped for it.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any

from dgx_lab.training import store
from dgx_lab.training.config import derived
from dgx_lab.training.context import TrainContext


def train(ctx: TrainContext) -> dict[str, Any]:
    cfg = ctx.config
    n_train = int(cfg["data"].get("limit") or 1000)
    plan = derived(cfg, n_train)
    total = plan["total_steps"]
    ctx.set_total(total)
    ctx.phase("training")
    rng = random.Random(int(cfg["data"]["seed"]))
    knobs = cfg.get("stub") or {}
    delay = float(knobs.get("delay_s", 0.02))
    start = store.read_status(ctx.run_id, ctx.root).get("step") or 0 if ctx.resume else 0
    every = max(1, plan["steps_per_epoch"])
    for step in range(start + 1, total + 1):
        if ctx.should_stop():
            ctx.checkpoint_dir("last")
            ctx.add_checkpoint("last", step - 1)
            return {
                "stopped": True,
                "model_dir": None,
                "adapter_dir": None,
                "metric": "accuracy",
                "notes": [],
            }
        epoch = step / every
        loss = 1.6 * math.exp(-3.0 * step / total) + 0.05 + rng.random() * 0.03
        ctx.log_step(
            step,
            epoch,
            loss,
            float(cfg["hyper"].get("lr", cfg["hyper"].get("lr_head", 1e-4))),
            grad_norm=0.8 + rng.random() * 0.2,
            tokens_per_s=4000 + rng.random() * 200,
            gpu_w=60 + rng.random() * 5,
            mem_gb=18.0,
        )
        if step % every == 0:
            val_loss = loss + 0.04 + (0.02 * epoch if knobs.get("overfit") else 0.0)
            better = ctx.log_eval(step, epoch, val_loss=val_loss, val_score=min(0.999, 1 - val_loss / 2))
            ctx.checkpoint_dir(f"step-{step}")
            ctx.add_checkpoint(f"step-{step}", step, best=better, val_loss=val_loss)
        time.sleep(delay)
    return {
        "stopped": False,
        "model_dir": None,
        "adapter_dir": None,
        "metric": "accuracy",
        "notes": ["Stub trainer: no weights were written."],
    }
