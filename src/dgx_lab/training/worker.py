"""The training subprocess: ``python -m dgx_lab.training.worker <run_dir> [--resume]``.

It owns every status change of its run, so the API and the UI only read. SIGTERM asks the trainer to checkpoint
and stop; the run then ends as ``cancelled`` and can be resumed.
"""

from __future__ import annotations

import importlib
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from dgx_lab.energy import PowerSampler
from dgx_lab.tracking import write_json
from dgx_lab.training import store
from dgx_lab.training.config import TRAINERS
from dgx_lab.training.context import TrainContext


def load_trainer(name: str) -> Any:
    if name != "stub" and name not in TRAINERS:
        raise ValueError(f"unknown trainer {name!r}")
    return importlib.import_module(f"dgx_lab.training.trainers.{name}")


def _finish(ctx: TrainContext, state: str, **changes: Any) -> None:
    store.update_status(ctx.run_id, ctx.root, state=state, finished_at=store.now(), **changes)


def run(run_dir: Path, *, resume: bool = False) -> int:
    root = run_dir.parent.parent
    run_id = run_dir.name
    config = store.read_config(run_id, root)["config"]
    ctx = TrainContext(run_id, config, root, resume=resume)
    signal.signal(signal.SIGTERM, lambda *_: ctx.request_stop())
    previous = store.read_status(run_id, root)
    store.update_status(
        run_id,
        root,
        state="running",
        pid=os.getpid(),
        error=None,
        finished_at=None,
        started_at=previous.get("started_at") or store.now(),
    )
    started = time.monotonic()
    sampler = PowerSampler()
    ctx.sampler = sampler
    try:
        with sampler:
            trainer = load_trainer(config["trainer"])
            result = trainer.train(ctx)
        seconds = round(
            time.monotonic() - started + float(((store.read_result(run_id, root) or {}).get("seconds")) or 0),
            1,
        )
        status = store.read_status(run_id, root)
        if result.get("stopped"):
            _write_result(ctx, result, seconds, sampler, model_id=None)
            _finish(ctx, "cancelled")
            return 0
        ctx.phase("registering")
        model_id = None
        if config["trainer"] != "stub" and config.get("mode") != "lr_find":  # a range test makes no model
            from dgx_lab.training.register import register

            model_id = register(ctx, result)
        _write_result(ctx, result, seconds, sampler, model_id=model_id, best=status.get("best"))
        ctx.phase("done")
        _finish(ctx, "succeeded", result_model_id=model_id)
        return 0
    except BaseException as exc:  # noqa: BLE001 - every failure must land in the status file
        traceback.print_exc()
        _finish(ctx, "failed", error=f"{type(exc).__name__}: {exc}")
        return 1


def _write_result(
    ctx: TrainContext,
    result: dict[str, Any],
    seconds: float,
    sampler: Any,
    *,
    model_id: str | None,
    best: dict[str, Any] | None = None,
) -> None:
    energy = sampler.summary(0) if sampler is not None else {}
    write_json(
        ctx.dir / "result.json",
        {
            "seconds": seconds,
            "best": best or store.read_status(ctx.run_id, ctx.root).get("best"),
            "metric": result.get("metric"),
            "checkpoints": ctx.checkpoints,
            "model_id": model_id,
            "model_dir": str(result["model_dir"]) if result.get("model_dir") else None,
            "adapter_dir": str(result["adapter_dir"]) if result.get("adapter_dir") else None,
            "notes": list(result.get("notes") or []),
            "energy_j": energy.get("energy_j"),
            "peak_mem_gb": energy.get("peak_mem_gb"),
            "stopped": bool(result.get("stopped")),
            "lr_find": result.get("lr_find"),
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    resume = "--resume" in args
    paths = [item for item in args if not item.startswith("--")]
    if len(paths) != 1:
        print("usage: python -m dgx_lab.training.worker <run_dir> [--resume]", file=sys.stderr)
        return 2
    return run(Path(paths[0]).resolve(), resume=resume)


if __name__ == "__main__":
    sys.exit(main())
