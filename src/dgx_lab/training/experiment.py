"""Experiments: one config, up to 12 variants, run one after another under a single GPU job. A learning curve is one
kind: the same config on growing slices of the training rows, to see whether more data is still worth it."""

from __future__ import annotations

import copy
import itertools
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from dgx_lab.catalog import dataset_by_id, model_by_id
from dgx_lab.jobs import ACTIVE, Job, JobCancelled, active_job, cancel_job, get_job, submit
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.tracking import RUN_ID_RE, new_run_id, read_json
from dgx_lab.training import preflight as pf
from dgx_lab.training import runner, store
from dgx_lab.training.config import validate_config
from dgx_lab.training.data import build_training_rows

MAX_VARIANTS = 12
KIND = "train-experiment"
EVAL_WAIT_S = 3600.0  # a queued evaluation waits this long for the previous Batch to finish
_LOCK = threading.RLock()
CURVE_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
CURVE_MIN, CURVE_MAX = 2, 6
RISING_MIN_POINTS = 1.0  # a last step that adds less than this (score points out of 100) counts as flattening
RISING_SLOPE_SHARE = 0.5  # ...and so does one whose gain per row is under half the step before it
KINDS = ("variants", "grid", "seeds", "learning_curve")


def experiments_dir(root: Path | None = None) -> Path:
    path = store.training_dir(root) / "experiments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(exp_id: str, root: Path | None) -> Path:
    if not RUN_ID_RE.match(exp_id):
        raise ValueError(f"Invalid experiment id: {exp_id}")
    return experiments_dir(root) / f"{exp_id}.json"


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        out[key] = (
            deep_merge(out[key], value)
            if isinstance(value, dict) and isinstance(out.get(key), dict)
            else copy.deepcopy(value)
        )
    return out


def _nest(path: str, value: Any) -> dict[str, Any]:
    out: Any = value
    for key in reversed(path.split(".")):
        out = {key: out}
    return out


def _flat(overrides: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for key, value in overrides.items():
        out += (
            _flat(value, f"{prefix}{key}.")
            if isinstance(value, dict) and value
            else [(f"{prefix}{key}", value)]
        )
    return out


def _label(pairs: list[tuple[str, Any]]) -> str:
    tails = [path.rsplit(".", 1)[-1] for path, _ in pairs]
    return ", ".join(
        f"{tail if tails.count(tail) == 1 else path}={value}"
        for (path, value), tail in zip(pairs, tails, strict=False)
    )


def _given(body: dict[str, Any]) -> list[str]:
    """The kinds present; an empty ``learning_curve`` object counts (it means the default fractions)."""
    return [
        key
        for key in KINDS
        if (body.get(key) is not None if key == "learning_curve" else body.get(key) not in (None, [], {}))
    ]


def curve_fractions(spec: Any) -> list[float]:
    """The sorted fractions of a ``learning_curve`` object: 2 to 6 different numbers above 0 and at most 1. Raises ValueError."""
    if not isinstance(spec, dict) or set(spec) - {"fractions"}:
        raise ValueError("learning_curve may only set fractions")
    fractions = spec.get("fractions", CURVE_FRACTIONS)
    if not isinstance(fractions, list) or not CURVE_MIN <= len(fractions) <= CURVE_MAX:
        raise ValueError(f"a learning curve needs {CURVE_MIN} to {CURVE_MAX} fractions")
    if not all(isinstance(f, (int, float)) and not isinstance(f, bool) and 0 < f <= 1 for f in fractions):
        raise ValueError("each fraction must be above 0 and at most 1")
    if len(set(fractions)) != len(fractions):
        raise ValueError("the fractions must all differ")
    return sorted(float(f) for f in fractions)


def expand(body: dict[str, Any]) -> list[dict[str, Any]]:
    """``[{label, overrides}]`` from exactly one of ``variants``, ``grid``, ``seeds`` or ``learning_curve``. Raises ValueError.
    Learning-curve variants also carry ``fraction``; ``create`` turns it into a row limit once the rows are counted."""
    given = _given(body)
    if len(given) != 1:
        raise ValueError("give exactly one of variants, grid, seeds or learning_curve")
    kind = given[0]
    out: list[dict[str, Any]] = []
    if kind == "learning_curve":
        out = [
            {
                "label": f"{f * 100:g}%",
                "fraction": f,
                "overrides": {"data": {"fixed_val": True}, "after": {"evaluate": "test"}},
            }
            for f in curve_fractions(body["learning_curve"])
        ]
    elif kind == "variants":
        items = body["variants"]
        if not isinstance(items, list) or not all(
            isinstance(v, dict) and isinstance(v.get("overrides"), dict) for v in items
        ):
            raise ValueError("each variant needs an overrides object")
        out = [
            {
                "label": str(v.get("label") or _label(_flat(v["overrides"])) or f"variant {i}"),
                "overrides": v["overrides"],
            }
            for i, v in enumerate(items, 1)
        ]
    elif kind == "grid":
        grid = body["grid"]
        if not isinstance(grid, dict) or not all(isinstance(v, list) and v for v in grid.values()):
            raise ValueError("grid must map each setting path to a non-empty list of values")
        total = 1
        for values in grid.values():
            total *= len(values)
        if total > MAX_VARIANTS:  # refuse before building the product
            raise ValueError(f"this grid makes {total} variants; the limit is {MAX_VARIANTS}")
        for combo in itertools.product(*grid.values()):
            pairs = list(zip(grid, combo, strict=False))
            overrides: dict[str, Any] = {}
            for path, value in pairs:
                overrides = deep_merge(overrides, _nest(path, value))
            out.append({"label": _label(pairs), "overrides": overrides})
    else:
        seeds = body["seeds"]
        if not isinstance(seeds, list) or not all(
            isinstance(s, int) and not isinstance(s, bool) for s in seeds
        ):
            raise ValueError("seeds must be a list of whole numbers")
        out = [{"label": f"seed {s}", "overrides": {"data": {"seed": s}}} for s in seeds]
    if len(out) > MAX_VARIANTS:
        raise ValueError(f"an experiment has at most {MAX_VARIANTS} variants, not {len(out)}")
    return out


def _model(raw: dict[str, Any], lab: Path) -> dict[str, Any] | None:
    """The base model card; a stub run may name a model that has no card."""
    try:
        return model_by_id(str(raw.get("base_model") or ""), lab_root=lab)
    except KeyError:
        if raw.get("trainer") == "stub":
            return None
        raise


def _variant_raw(base: dict[str, Any], variant: dict[str, Any], lab: Path) -> dict[str, Any]:
    """The variant's config, named and with its preset applied."""
    raw = deep_merge(base, variant["overrides"])
    raw["name"] = variant["name"]
    return pf.resolve_raw(raw, _model(raw, lab))


def _unique_names(name: str, count: int, lab: Path) -> list[str]:
    taken, out, n = pf._taken_names(lab), [], 1
    while len(out) < count:
        suffix = f"-{n}"
        candidate = name[: 64 - len(suffix)] + suffix
        if candidate not in taken:
            out.append(candidate)
        n += 1
    return out


def create(body: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate every variant, then store the experiment (queued). Raises ValueError naming the variant, or KeyError."""
    lab = ensure_data_layout(root or data_root())
    name = str(body.get("name") or "").strip()
    base = body.get("config")
    if not name:
        raise ValueError("an experiment needs a name")
    if not isinstance(base, dict):
        raise ValueError("config must be an object")
    variants = expand(body)
    for variant, unique in zip(variants, _unique_names(name, len(variants), lab), strict=False):
        variant["name"] = unique
    curve = None
    if _given(body) == ["learning_curve"]:
        base, total = _curve_base(base, variants[0]["name"], lab)
        for variant in variants:
            rows = total if variant["fraction"] == 1 else round(variant["fraction"] * total)
            if variant["fraction"] < 1:  # the whole set keeps the base config's own limit (normally none)
                variant["overrides"]["data"]["limit"] = rows
            variant["rows"], variant["label"] = rows, f"{variant['label']} ({rows:,} rows)"
        curve = {"fractions": [v["fraction"] for v in variants], "total_rows": total}
    for variant in variants:
        try:
            raw = _variant_raw(base, variant, lab)
            dataset_by_id(str(raw.get("dataset_id") or ""), lab_root=lab, materialize=False)
            validate_config(raw, _model(raw, lab))
        except KeyError as exc:
            raise KeyError(f"variant {variant['label']}: unknown model or dataset {exc.args[0]}") from exc
        except ValueError as exc:
            raise ValueError(f"variant {variant['label']}: {exc}") from exc
        variant["state"], variant["run_id"] = "queued", None
    exp_id = new_run_id({"experiment": name, "variants": [v["label"] for v in variants]})
    experiment = {
        "id": exp_id,
        "name": name,
        "created_at": store.now(),
        "state": "queued",
        "base_config": base,
        "variants": variants,
        "run_ids": [],
        "current": None,
        "job_id": None,
    }
    if curve:
        experiment["learning_curve"] = curve
    _save(_path(exp_id, lab), experiment)
    return experiment


def _curve_base(base: dict[str, Any], name: str, lab: Path) -> tuple[dict[str, Any], int]:
    """The base config with its preset applied (so the preset cannot undo a variant's row limit), and how many training
    rows it has after the recipe: the number preflight shows. Raises KeyError or ValueError."""
    try:
        dataset_by_id(str(base.get("dataset_id") or ""), lab_root=lab, materialize=False)
        model = _model(base, lab)
        resolved = pf.resolve_raw(base, model)
        config = validate_config(deep_merge({**resolved, "name": name}, {"data": {"fixed_val": True}}), model)
        return resolved, len(build_training_rows(config, lab)[0])
    except KeyError as exc:
        raise KeyError(f"learning curve: unknown model or dataset {exc.args[0]}") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"learning curve: {exc}") from exc


def curve_verdict(points: list[dict[str, Any]]) -> dict[str, Any]:
    """``{score, trend, text}`` for points sorted by rows. Uses the test score when every point has one, else validation.
    The last step is "rising" when it adds at least RISING_MIN_POINTS and, with three or more points, its gain per row
    is at least RISING_SLOPE_SHARE of the step before; otherwise "flattening"."""
    score = "test_score" if points and all(p.get("test_score") is not None for p in points) else "val_score"
    usable = [p for p in points if p.get(score) is not None]
    label = "test" if score == "test_score" else "validation"
    if len(usable) < 2:
        return {
            "score": label,
            "trend": None,
            "text": "The verdict needs at least two finished runs with a score.",
        }
    a, b = usable[-2], usable[-1]
    gain = (b[score] - a[score]) * 100
    rising = gain >= RISING_MIN_POINTS
    if rising and len(usable) >= 3:
        before = usable[-3]
        slope_before = (a[score] - before[score]) / max(1, a["rows"] - before["rows"])
        slope_last = (b[score] - a[score]) / max(1, b["rows"] - a["rows"])
        rising = slope_last >= RISING_SLOPE_SHARE * slope_before
    trend = "rising" if rising else "flattening"
    text = (
        f"Going from {a['rows']:,} to {b['rows']:,} rows added {gain:+.1f} points; "
        f"the curve is {'still rising' if rising else 'flattening'}."
    )
    return {"score": label, "trend": trend, "text": text}


def curve(exp_id: str, root: Path | None = None) -> dict[str, Any]:
    """``{points: [{fraction, rows, run_id, val_loss, val_score, test_score, seconds}], score, trend, verdict}`` for the
    finished runs of a learning curve, sorted by rows. Raises FileNotFoundError, or ValueError for another kind."""
    from dgx_lab.training.compare import tuned_test

    lab = ensure_data_layout(root or data_root())
    experiment = read(exp_id, lab)
    if not experiment.get("learning_curve"):
        raise ValueError("this experiment is not a learning curve")
    runs = {run["id"]: run for run in experiment["runs"]}
    points = []
    for variant in experiment["variants"]:
        run = runs.get(variant.get("run_id") or "")
        if not run or run["state"] != "succeeded":
            continue
        best = run.get("best") or {}
        test = tuned_test(store.read_config(run["id"], lab)["config"], lab)
        points.append(
            {
                "fraction": variant["fraction"],
                "rows": variant["rows"],
                "run_id": run["id"],
                "val_loss": best.get("val_loss"),
                "val_score": best.get("val_score"),
                "test_score": test["value"] if test else None,
                "seconds": run["seconds"],
            }
        )
    points.sort(key=lambda p: p["rows"])
    verdict = curve_verdict(points)
    return {
        "points": points,
        "score": verdict["score"],
        "trend": verdict["trend"],
        "verdict": verdict["text"],
    }


def _save(path: Path, data: dict[str, Any]) -> None:
    """Atomic, so a poll never reads half a file."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _update(exp_id: str, lab: Path, **changes: Any) -> dict[str, Any]:
    with _LOCK:
        experiment = {**read_json(_path(exp_id, lab)), **changes}
        _save(_path(exp_id, lab), experiment)
        return experiment


def _set_variant(exp_id: str, lab: Path, index: int, **changes: Any) -> None:
    with _LOCK:
        variants = read_json(_path(exp_id, lab))["variants"]
        variants[index].update(changes)
        _update(exp_id, lab, variants=variants)


def _cancel_rest(exp_id: str, lab: Path, start: int) -> None:
    with _LOCK:
        variants = read_json(_path(exp_id, lab))["variants"]
        for variant in variants[start:]:
            if variant.get("state") == "queued":
                variant["state"] = "cancelled"
        _update(exp_id, lab, variants=variants)


def read(exp_id: str, root: Path | None = None) -> dict[str, Any]:
    """The experiment with each run's summary under ``runs``; one whose job died reads as ``interrupted``."""
    lab = ensure_data_layout(root or data_root())
    path = _path(exp_id, lab)
    if not path.exists():
        raise FileNotFoundError(f"Unknown experiment: {exp_id}")
    experiment = read_json(path)
    if experiment["state"] in ACTIVE and experiment.get("job_id"):
        try:
            alive = get_job(experiment["job_id"], lab)["status"] in ACTIVE
        except FileNotFoundError:
            alive = False
        if not alive:
            experiment["state"], experiment["current"] = "interrupted", None
            for variant in experiment["variants"]:
                if variant.get("state") in {"queued", "running"}:
                    variant["state"] = "interrupted"
    runs = []
    for run_id in experiment["run_ids"]:
        try:
            runs.append(store.summary(run_id, lab))
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return {**experiment, "runs": runs}


def list_experiments(root: Path | None = None) -> list[dict[str, Any]]:
    lab = ensure_data_layout(root or data_root())
    out = []
    for path in sorted(experiments_dir(lab).glob("*.json"), reverse=True):
        try:
            out.append(read(path.stem, lab))
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return out


def _run_all(job: Job, exp_id: str, lab: Path, stop_server: bool) -> dict[str, Any]:
    experiment = _update(exp_id, lab, state="running", job_id=job.id)
    base, variants = experiment["base_config"], experiment["variants"]
    state, succeeded = "succeeded", []
    for index, variant in enumerate(variants):
        if job.cancelled:
            state = "cancelled"
            _cancel_rest(exp_id, lab, index)
            break
        job.progress(index, len(variants), f"variant {index + 1} of {len(variants)}: {variant['label']}")
        try:
            raw = _variant_raw(base, variant, lab)
            run_id = runner.prepare(
                raw, stop_server=stop_server, lab=lab, experiment={"id": exp_id, "label": variant["label"]}
            )
        except Exception as exc:  # noqa: BLE001 - failed at start: the later variants would fail the same way
            _set_variant(
                exp_id,
                lab,
                index,
                state="failed",
                error=str(exc.args[0] if isinstance(exc, KeyError) else exc),
            )
            _cancel_rest(exp_id, lab, index + 1)
            state = "failed"
            break
        with _LOCK:
            _update(exp_id, lab, run_ids=[*read_json(_path(exp_id, lab))["run_ids"], run_id], current=run_id)
        _set_variant(exp_id, lab, index, state="running", run_id=run_id)
        store.update_status(run_id, lab, job_id=job.id)
        try:
            runner.supervise_run(job, run_id, lab, stop_server=stop_server, resume=False)
            _set_variant(exp_id, lab, index, state="succeeded")
            succeeded.append(run_id)
        except JobCancelled:
            _set_variant(exp_id, lab, index, state="cancelled")
            _cancel_rest(exp_id, lab, index + 1)
            state = "cancelled"
            break
        except Exception as exc:  # noqa: BLE001 - a failed run does not stop the others
            _set_variant(exp_id, lab, index, state="failed", error=str(exc))
            state = "failed"
    _update(exp_id, lab, state=state, current=None)
    for run_id in succeeded:  # evaluations come after all the training, one Batch at a time
        end = time.monotonic() + EVAL_WAIT_S
        while active_job("pipeline") and time.monotonic() < end and not job.cancelled:
            time.sleep(1.0)
        runner.auto_evaluate(run_id, lab, job)
    return {"experiment_id": exp_id, "state": state}


def launch(exp_id: str, root: Path | None = None, *, stop_server: bool = False) -> dict[str, Any]:
    """Start the supervisor job. Raises JobBusy while another job holds the GPU."""
    lab = ensure_data_layout(root or data_root())
    job = submit(
        KIND,
        store.TRAIN_RESOURCE,
        lambda j: _run_all(j, exp_id, lab, stop_server),
        params={"experiment_id": exp_id},
        root=lab,
    )
    _update(exp_id, lab, job_id=job["id"])
    return job


def start(body: dict[str, Any], root: Path | None = None, *, stop_server: bool = False) -> dict[str, Any]:
    """Create and launch. Returns ``{"experiment", "job"}``."""
    lab = ensure_data_layout(root or data_root())
    experiment = create(body, lab)
    try:
        job = launch(experiment["id"], lab, stop_server=stop_server)
    except Exception:
        _path(experiment["id"], lab).unlink(missing_ok=True)
        raise
    return {"experiment": read(experiment["id"], lab), "job": job}


def cancel(exp_id: str, root: Path | None = None) -> dict[str, Any]:
    """Stop the current run (it checkpoints); the variants still waiting become cancelled."""
    lab = ensure_data_layout(root or data_root())
    experiment = read(exp_id, lab)
    if experiment["state"] not in ACTIVE:
        raise ValueError(f"the experiment is already {experiment['state']}")
    cancel_job(experiment["job_id"], lab)
    return read(exp_id, lab)
