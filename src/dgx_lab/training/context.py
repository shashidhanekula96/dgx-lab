"""What a trainer sees. The worker builds one ``TrainContext`` and hands it to ``trainer.train(ctx)``.

A trainer reports through the context and never writes run files itself, so every trainer produces the same
metrics, status and checkpoint records and the UI needs no per-trainer code.

Trainer contract
----------------
``train(ctx) -> dict`` runs the whole fit and returns::

    {"stopped": bool,            # True when ctx.should_stop() ended it early (a checkpoint was saved)
     "model_dir": Path | None,   # full weights to register as a model (Laya, or LoRA merged)
     "adapter_dir": Path | None, # LoRA adapter, kept even when merged
     "metric": "accuracy" | "loss",
     "notes": [str]}             # short plain-language facts for the result card

It calls ``ctx.phase(...)``, ``ctx.log_step(...)`` every optimizer step, ``ctx.log_eval(...)`` at each evaluation,
``ctx.add_checkpoint(...)`` for each saved checkpoint, and checks ``ctx.should_stop()`` between steps.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from dgx_lab.training import store


class TrainContext:
    def __init__(self, run_id: str, config: dict[str, Any], root: Path, *, resume: bool = False) -> None:
        self.run_id = run_id
        self.config = config
        self.root = root
        self.resume = resume
        self.dir = store.run_path(run_id, root)
        self.checkpoints: list[dict[str, Any]] = []
        self._stop = False
        self._started = time.monotonic()
        self._best: dict[str, Any] | None = None
        self.sampler: Any | None = (
            None  # a PowerSampler the worker starts; trainers read it through hardware()
        )
        self.model_dir = root / "models" / config["name"]  # where full weights go; register() makes the card
        self.adapter_dir = root / "adapters" / config["name"]  # where a LoRA adapter goes
        if resume:  # carry the best result and the checkpoints that still exist across a stop
            self._best = store.read_status(run_id, root).get("best")
            kept = (store.read_result(run_id, root) or {}).get("checkpoints") or []
            self.checkpoints = [c for c in kept if (self.dir / "checkpoints" / str(c.get("name"))).exists()]

    # -- control ---------------------------------------------------------------------------------
    def request_stop(self) -> None:
        self._stop = True

    def should_stop(self) -> bool:
        return self._stop

    def checkpoint_dir(self, name: str) -> Path:
        path = self.dir / "checkpoints" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def hardware(self) -> dict[str, float | None]:
        """Latest GPU power (watts) and memory (GB) for ``log_step``. Empty values when there is no GPU reading."""
        samples = list(getattr(self.sampler, "samples", None) or [])
        power = next((p for _, p, _ in reversed(samples) if p is not None), None)
        memory = next((m for _, _, m in reversed(samples) if m is not None), None)
        return {
            "gpu_w": None if power is None else round(power, 1),
            "mem_gb": None if memory is None else round(memory / 1024.0, 2),
        }

    # -- reporting -------------------------------------------------------------------------------
    def phase(self, name: str, **changes: Any) -> None:
        if name not in store.PHASES:
            raise ValueError(f"unknown phase {name!r}")
        store.update_status(self.run_id, self.root, phase=name, **changes)

    def set_total(self, total_steps: int) -> None:
        store.update_status(self.run_id, self.root, total_steps=int(total_steps))

    def log_step(self, step: int, epoch: float, loss: float, lr: float, **extra: Any) -> None:
        """One optimizer step. ``extra`` may carry ``grad_norm``, ``tokens_per_s``, ``rows_per_s``, ``gpu_w``, ``mem_gb``."""
        line = {
            "kind": "step",
            "t": round(time.monotonic() - self._started, 2),
            "step": int(step),
            "epoch": round(epoch, 4),
            "loss": loss,
            "lr": lr,
            **{k: v for k, v in extra.items() if v is not None},
        }
        store.append_metric(self.run_id, line, self.root)
        store.update_status(self.run_id, self.root, step=int(step), epoch=round(epoch, 4))

    def log_eval(
        self,
        step: int,
        epoch: float,
        *,
        val_loss: float | None = None,
        val_score: float | None = None,
        metric: str = "accuracy",
    ) -> bool:
        """One evaluation on the validation rows. Returns True when it is the best so far (lowest loss, else highest score)."""
        line = {
            "kind": "eval",
            "t": round(time.monotonic() - self._started, 2),
            "step": int(step),
            "epoch": round(epoch, 4),
            "val_loss": val_loss,
            "val_score": val_score,
            "metric": metric,
        }
        store.append_metric(self.run_id, {k: v for k, v in line.items() if v is not None}, self.root)
        best = self._best
        better = best is None or (
            (val_loss is not None and best.get("val_loss") is not None and val_loss < best["val_loss"])
            or (val_loss is None and val_score is not None and val_score > (best.get("val_score") or -1))
        )
        if better:
            self._best = {
                "step": int(step),
                "epoch": round(epoch, 4),
                "val_loss": val_loss,
                "val_score": val_score,
            }
            store.update_status(self.run_id, self.root, best=self._best)
        return better

    def add_checkpoint(self, name: str, step: int, *, best: bool = False, **info: Any) -> None:
        path = self.dir / "checkpoints" / name
        size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0
        self.checkpoints = [c for c in self.checkpoints if c["name"] != name]
        self.checkpoints.append(
            {"name": name, "step": int(step), "best": best, "size_mb": round(size / 1e6, 1), **info}
        )
