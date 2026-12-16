# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""``dgxlab`` CLI — doctor | score | serve | train | run | rerun | compare | status | check-endpoint | init-config | credits | check-host."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from dgx_lab import API_TOKEN_ENV, AUTHOR, COPYRIGHT, __version__, credits
from dgx_lab.endpoint import EndpointError, validate_endpoint
from dgx_lab.evals import DEFAULT_MAX_TOKENS, list_models, run_golden_eval
from dgx_lab.host import check_host, detect_profile
from dgx_lab.kpis import evaluate_kpis, load_kpi_config
from dgx_lab.paths import bundled_default, data_root, ensure_data_layout, load_config, resolve_resource
from dgx_lab.ports import MODEL_BASE_URL
from dgx_lab.tracking import (
    compare_runs,
    create_run,
    list_runs,
    load_run,
    update_run_status,
    write_json,
)

BASE_URL_ENV = "DGX_LAB_BASE_URL"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_S = 120.0
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CliError(Exception):
    """User-facing error: printed as one line, exit code 2."""


@dataclass
class RunSettings:
    """Resolved settings for executing a run. Never persisted with the token."""

    base_url: str
    model: str
    token: str
    no_auth: bool
    golden: Path
    kpi_config: Path
    timeout_s: float
    max_tokens: int
    temperature: float
    strip_reasoning: bool = True

    def public(self) -> dict[str, Any]:
        """Token-free view stored on the run record."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "auth": "none" if self.no_auth and not self.token else "bearer",
            "golden": str(self.golden),
            "kpi_config": str(self.kpi_config),
            "timeout_s": self.timeout_s,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "strip_reasoning": self.strip_reasoning,
        }


def _section(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key)
    return value if isinstance(value, dict) else {}


def _resolve_token(args: argparse.Namespace, serve: dict[str, Any]) -> str:
    """--token > env var named by serve.api_key_env > DGX_LAB_API_TOKEN."""
    if getattr(args, "token", None):
        return str(args.token).strip()
    env_name = serve.get("api_key_env")
    if env_name:
        if not isinstance(env_name, str) or not ENV_NAME_RE.match(env_name):
            raise CliError(
                "serve.api_key_env must be the NAME of an environment variable "
                "(e.g. OPENAI_API_KEY), not the token itself"
            )
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    return os.environ.get(API_TOKEN_ENV, "").strip()


def resolve_run_settings(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    config_origin: Path | None,
) -> RunSettings:
    """Merge CLI flags > environment > experiment YAML > defaults."""
    serve = _section(cfg, "serve")
    model_cfg = _section(cfg, "model")
    resources = _section(cfg, "resources")

    base_url = (
        getattr(args, "base_url", None)
        or os.environ.get(BASE_URL_ENV, "").strip()
        or serve.get("base_url")
        or DEFAULT_BASE_URL
    )
    model = getattr(args, "model", None) or serve.get("model_name") or model_cfg.get("served_name")
    if not model:
        raise CliError("No model configured. Set serve.model_name in the experiment or pass --model")

    eval_cfg = _section(cfg, "eval")
    golden_value = getattr(args, "golden", None) or eval_cfg.get("golden")
    kpi_value = getattr(args, "kpi_config", None) or _section(cfg, "kpis").get("config")
    golden = (
        resolve_resource(golden_value, relative_to=config_origin)
        if golden_value
        else bundled_default("golden")
    )
    kpi_config = (
        resolve_resource(kpi_value, relative_to=config_origin) if kpi_value else bundled_default("kpis")
    )

    try:
        timeout_s = float(resources.get("timeout_s") or DEFAULT_TIMEOUT_S)
        max_tokens = int(serve.get("max_tokens") or DEFAULT_MAX_TOKENS)
        temperature = float(serve.get("temperature") or 0.0)
    except (TypeError, ValueError) as exc:
        raise CliError(f"Invalid numeric value in experiment config: {exc}") from exc

    return RunSettings(
        base_url=str(base_url),
        model=str(model),
        token=_resolve_token(args, serve),
        no_auth=bool(getattr(args, "no_auth", False)),
        golden=golden,
        kpi_config=kpi_config,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=temperature,
        strip_reasoning=_as_bool(eval_cfg.get("strip_reasoning", True), "eval.strip_reasoning"),
    )


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise CliError(f"{name} must be true or false, got {value!r}")


def cmd_run(args: argparse.Namespace) -> int:
    ensure_data_layout()
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise CliError(f"Experiment config not found: {args.config}")
    run_id, dest = create_run(config_path, extra_meta={"cli": "run"})
    print(f"created run {run_id}")
    print(f"  path: {dest}")
    if args.execute:
        return _execute_run(run_id, args)
    return 0


def cmd_rerun(args: argparse.Namespace) -> int:
    ensure_data_layout()
    prior = load_run(args.run_id)
    frozen_path = prior["path"] / "config.frozen.yaml"
    origin = prior["meta"].get("origin_config") or prior["meta"].get("source_config")
    run_id, dest = create_run(
        frozen_path,
        extra_meta={"cli": "rerun", "rerun_of": args.run_id, "origin_config": origin},
    )
    print(f"rerun of {args.run_id} -> {run_id}")
    print(f"  path: {dest}")
    if args.execute:
        return _execute_run(run_id, args)
    return 0


def _execute_run(run_id: str, args: argparse.Namespace) -> int:
    run = load_run(run_id)
    origin = run["meta"].get("origin_config") or run["meta"].get("source_config")
    try:
        settings = resolve_run_settings(run["config"], args, config_origin=Path(origin) if origin else None)
        endpoint = validate_endpoint(
            settings.base_url,
            token=settings.token,
            require_token=True,
            allow_no_auth=settings.no_auth,
        )
        update_run_status(run_id, "running", extra={"execution": settings.public()})
        report = run_golden_eval(
            settings.golden,
            base_url=endpoint.base_url,
            token=settings.token or None,
            model=settings.model,
            timeout=settings.timeout_s,
            temperature=settings.temperature,
            default_max_tokens=settings.max_tokens,
            allow_no_auth=settings.no_auth,
            strip_reasoning=settings.strip_reasoning,
        )
        metrics = report.to_dict()
        kpi_report = evaluate_kpis(metrics, load_kpi_config(settings.kpi_config))
    except Exception as exc:
        # Never leave a run stuck in "running": record the failure, then surface it.
        update_run_status(run_id, "failed", notes=f"{type(exc).__name__}: {exc}")
        raise

    metrics["kpi"] = kpi_report.to_dict()
    write_json(run["path"] / "metrics.json", metrics)
    status = "passed" if kpi_report.ok else "failed_kpi"
    update_run_status(run_id, status, metrics=metrics)
    print(json.dumps({"run_id": run_id, "status": status, "kpi": kpi_report.to_dict()}, indent=2))

    failed = [c for c in metrics["cases"] if not c["ok"]]
    if failed:
        print(f"\n{len(failed)}/{metrics['n']} golden cases failed:", file=sys.stderr)
        for case in failed[:5]:
            print(f"  - {case['id']}: {'; '.join(case['errors'])[:200]}", file=sys.stderr)
        if len(failed) == metrics["n"]:
            print(
                "  hint: every case failed — run `dgxlab check-endpoint` to verify the "
                "URL, token and model name",
                file=sys.stderr,
            )
    return 0 if kpi_report.ok else 1


def cmd_check_endpoint(args: argparse.Namespace) -> int:
    """Connectivity + auth check: GET /v1/models and confirm the model exists."""
    cfg: dict[str, Any] = {}
    config_origin = None
    if args.config:
        config_origin = Path(args.config).expanduser().resolve()
        if not config_origin.is_file():
            raise CliError(f"Experiment config not found: {args.config}")
        cfg = load_config(config_origin)
    serve = _section(cfg, "serve")
    base_url = (
        args.base_url or os.environ.get(BASE_URL_ENV, "").strip() or serve.get("base_url") or DEFAULT_BASE_URL
    )
    token = _resolve_token(args, serve)
    endpoint = validate_endpoint(base_url, token=token, require_token=True, allow_no_auth=args.no_auth)
    auth = "bearer token" if token else "none"
    print(f"endpoint: {endpoint.api_url('models')}  (auth: {auth})")
    models = list_models(endpoint, token=token or None)
    print(f"reachable: yes — {len(models)} model(s) served")
    for model_id in models:
        print(f"  - {model_id}")
    wanted = args.model or serve.get("model_name")
    if wanted:
        if models and wanted not in models:
            print(f"WARNING: model {wanted!r} is not in the served list", file=sys.stderr)
            return 1
        print(f"model {wanted!r}: OK")
    return 0


def cmd_init_config(args: argparse.Namespace) -> int:
    """Write a starter experiment YAML the user can edit."""
    dest = Path(args.output).expanduser()
    if dest.exists() and not args.force:
        raise CliError(f"{dest} already exists (use --force to overwrite)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundled_default("experiment"), dest)
    print(f"wrote {dest}")
    print("next: edit serve.base_url / serve.model_name, then run")
    print(f"  dgxlab check-endpoint --config {dest}")
    print(f"  dgxlab run {dest} --execute")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    diff = compare_runs(args.left, args.right)
    print(json.dumps(diff, indent=2, default=str))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ensure_data_layout()
    if args.run_id:
        run = load_run(args.run_id)
        payload: dict[str, Any] = {
            "meta": run["meta"],
            "config_keys": sorted(run["config"].keys()),
            "path": str(run["path"]),
        }
        metrics_path = run["path"] / "metrics.json"
        if metrics_path.exists():
            payload["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(json.dumps(payload, indent=2, default=str))
        return 0
    runs = list_runs()
    print(json.dumps({"data_root": str(data_root()), "runs": runs}, indent=2, default=str))
    return 0


GENERATION_FLAGS = (
    "temperature",
    "max_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "concurrency",
)


def cmd_score(args: argparse.Namespace) -> int:
    """Score one model on one dataset split, the same call the Pipeline page makes."""
    import os

    from dgx_lab.pipeline import run_pipeline

    generation = {key: getattr(args, key) for key in GENERATION_FLAGS if getattr(args, key) is not None}
    if args.thinking is not None:
        generation["thinking"] = args.thinking == "on"
    kwargs: dict[str, Any] = {
        "model_id": args.model,
        "dataset_id": args.dataset,
        "split": args.split,
        "runner": args.runner,
        "library_id": args.library,
        "limit": args.limit,
        "base_url": args.base_url,
        "token": args.token or os.environ.get("DGX_LAB_API_TOKEN", ""),
        "generation": generation or None,
        "system_prompt": args.system_prompt,
        "prompt_id": args.prompt_id,
        "judge_model": args.judge_model,
        "decision_adapter": args.decision_adapter,
    }
    result = run_pipeline(**kwargs)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("status") == "passed" else 1


def _run_job_sync(kind: str, resource: str, fn: Any, params: dict[str, Any]) -> int:
    from dgx_lab.jobs import submit

    state = submit(kind, resource, fn, params=params, wait=True)
    for line in state.get("log") or []:
        print(line)
    print(json.dumps({k: state.get(k) for k in ("id", "status", "result", "error")}, indent=2, default=str))
    return 0 if state.get("status") == "succeeded" else 1


def cmd_download_model(args: argparse.Namespace) -> int:
    from dgx_lab.model_server import download_model

    return _run_job_sync(
        "model-download",
        f"model:{args.model_id}",
        lambda job: download_model(args.model_id, job),
        {"model_id": args.model_id},
    )


def cmd_serve(args: argparse.Namespace) -> int:
    from dgx_lab.audit import audit
    from dgx_lab.model_server import SERVE_RESOURCE, swap_model

    audit("serve", model_id=args.model_id, via="cli")
    return _run_job_sync(
        "serve",
        SERVE_RESOURCE,
        lambda job: swap_model(args.model_id, job, timeout_s=args.timeout, wait=not args.no_wait),
        {"model_id": args.model_id, "timeout_s": args.timeout},
    )


def cmd_stop_serving(_args: argparse.Namespace) -> int:
    from dgx_lab.audit import audit
    from dgx_lab.model_server import SERVE_RESOURCE, read_serving, stop_serving

    audit("serve.stop", model_id=read_serving().get("model_id"), via="cli")
    return _run_job_sync("serve-stop", SERVE_RESOURCE, stop_serving, {})


def _train_wait(started: dict[str, Any]) -> int:
    """Block until the run's job ends (the job thread dies with this process). Ctrl-C stops the run so it can be resumed."""
    import time

    from dgx_lab.jobs import get_job
    from dgx_lab.training import runner, store

    run_id, job_id = started["run"]["id"], started["job"]["id"]
    print(json.dumps(started["run"], indent=2, default=str))
    try:
        while get_job(job_id)["status"] in {"queued", "running"}:
            time.sleep(1.0)
    except KeyboardInterrupt:
        runner.cancel(run_id)
        while get_job(job_id)["status"] in {"queued", "running"}:
            time.sleep(1.0)
    final = store.summary(run_id)
    print(json.dumps(final, indent=2, default=str))
    return 0 if final["state"] == "succeeded" else 1


def _experiment_wait(started: dict[str, Any]) -> int:
    """Like ``_train_wait`` for an experiment: Ctrl-C stops the current run and cancels the rest."""
    import time

    from dgx_lab.jobs import get_job
    from dgx_lab.training import experiment

    exp_id, job_id = started["experiment"]["id"], started["job"]["id"]
    print(json.dumps(started["experiment"], indent=2, default=str))
    try:
        while get_job(job_id)["status"] in {"queued", "running"}:
            time.sleep(1.0)
    except KeyboardInterrupt:
        experiment.cancel(exp_id)
        while get_job(job_id)["status"] in {"queued", "running"}:
            time.sleep(1.0)
    final = experiment.read(exp_id)
    print(json.dumps(final, indent=2, default=str))
    return 0 if final["state"] == "succeeded" else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    """What this machine can run: local vLLM, Ollama, endpoint models; and what to do next."""
    from dgx_lab.catalog import list_models
    from dgx_lab.endpoints import ENDPOINT_ENGINES, readiness
    from dgx_lab.host import host_platform

    report = check_host(probe_docker_gpu=args.probe_docker_gpu)
    print(f"platform: {host_platform()}")
    print(report.summary())
    endpoint_cards = [m for m in list_models() if m.get("engine") in ENDPOINT_ENGINES]
    if endpoint_cards:
        print("\nOllama / endpoint models:")
        for card in endpoint_cards:
            ready, blocker = readiness(card)
            print(
                f"  [{'OK  ' if ready else 'WAIT'}] {card['id']} ({card['engine']}){'' if ready else ': ' + str(blocker)}"
            )
    ollama_ok = any(c.name == "ollama" and c.ok for c in report.checks)
    print("\nNext:")
    if report.ok:
        print(
            "  dgxlab download-model <model-id> && dgxlab serve <model-id>   # local vLLM; ids are in configs/models"
        )
    if ollama_ok:
        print("  Models tab -> Add model -> Ollama, or: dgxlab download-model <ollama-model-id>")
    if not report.ok and not ollama_ok:
        print(
            "  No local GPU serving here. Install Ollama (https://ollama.com) or add an OpenAI-compatible endpoint"
        )
        print("  on the Models tab (LM Studio, llama.cpp server, a cloud vLLM, OpenAI, OpenRouter).")
    print("  ./startup.sh   then open http://127.0.0.1:8080")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from dgx_lab.jobs import JobBusy
    from dgx_lab.training import compare, experiment, runner, store
    from dgx_lab.training.preflight import rerun_config

    try:
        if args.action == "compare":
            print(json.dumps(compare.compare(args.run_ids), indent=2, default=str))
            return 0
        if args.action == "clean":
            print(json.dumps(store.clean_checkpoints(args.run_id, preview=args.preview), indent=2))
            return 0
        if args.action == "experiment":
            body = json.loads(Path(args.config).read_text(encoding="utf-8"))
            kinds = ("variants", "grid", "seeds", "learning_curve")
            if not isinstance(
                body.get("config"), dict
            ):  # a plain config with variants, grid, seeds or learning_curve beside it
                body = {
                    "name": body.get("name"),
                    "config": {k: v for k, v in body.items() if k not in kinds},
                    **{k: body[k] for k in kinds if k in body},
                }
            return _experiment_wait(experiment.start(body, stop_server=args.stop_server))
        if args.action == "list":
            print(json.dumps(store.list_runs(), indent=2, default=str))
            return 0
        if args.action == "show":
            payload = {
                "summary": store.summary(args.run_id),
                **store.read_config(args.run_id),
                "status": store.read_status(args.run_id),
                "result": store.read_result(args.run_id),
            }
            print(json.dumps(payload, indent=2, default=str))
            return 0
        if args.action == "resume":
            return _train_wait(runner.resume(args.run_id, stop_server=args.stop_server))
        if args.config:
            raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        else:  # --run: the same config again, under a fresh name
            raw = rerun_config(args.run, ensure_data_layout())
        return _train_wait(runner.start(raw, stop_server=args.stop_server))
    except (FileNotFoundError, KeyError, ValueError, JobBusy) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def cmd_credits(_args: argparse.Namespace) -> int:
    print(credits(), end="")
    return 0


def cmd_check_host(args: argparse.Namespace) -> int:
    profile = detect_profile(
        probe_docker_gpu=bool(args.probe_docker_gpu),
        preferred_disk_gb=float(args.preferred_disk_gb),
    )
    print(profile.summary())
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, default=str))
    return 0


def _add_endpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--token", default=None, help=f"Bearer token (default: ${API_TOKEN_ENV})")
    p.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible base URL, with or without /v1 (default: ${BASE_URL_ENV}, "
        f"then serve.base_url, then {DEFAULT_BASE_URL})",
    )
    p.add_argument("--model", default=None, help="Model id (default: serve.model_name)")
    p.add_argument(
        "--no-auth",
        action="store_true",
        help="Allow a loopback server without a token (Ollama, LM Studio, llama.cpp). "
        "Rejected for remote endpoints.",
    )


def _add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--execute", action="store_true", help="Also run golden eval + KPI gates")
    _add_endpoint_args(p)
    p.add_argument("--kpi-config", type=Path, default=None, help="KPI YAML (default: kpis.config)")
    p.add_argument("--golden", type=Path, default=None, help="Golden JSONL (default: eval.golden)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dgxlab",
        description=(
            f"DGX Lab: benchmark, evaluate and fine-tune LLMs on your own machine ({AUTHOR}). {COPYRIGHT}."
        ),
    )
    parser.add_argument("--version", action="version", version=f"dgx-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Freeze experiment config into a new run id")
    p_run.add_argument("config", type=Path, help="Experiment YAML path")
    _add_eval_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_rerun = sub.add_parser("rerun", help="Create a new run from a prior frozen config")
    p_rerun.add_argument("run_id")
    _add_eval_args(p_rerun)
    p_rerun.set_defaults(func=cmd_rerun)

    p_ep = sub.add_parser("check-endpoint", help="Verify URL, auth and model against GET /v1/models")
    p_ep.add_argument("--config", default=None, help="Read serve.* from this experiment YAML")
    _add_endpoint_args(p_ep)
    p_ep.set_defaults(func=cmd_check_endpoint)

    p_init = sub.add_parser("init-config", help="Write a starter experiment YAML")
    p_init.add_argument("-o", "--output", default="dgx-lab.yaml", help="Destination (default: dgx-lab.yaml)")
    p_init.add_argument("--force", action="store_true", help="Overwrite an existing file")
    p_init.set_defaults(func=cmd_init_config)

    p_cmp = sub.add_parser("compare", help="Diff two run configs and metrics")
    p_cmp.add_argument("left")
    p_cmp.add_argument("right")
    p_cmp.set_defaults(func=cmd_compare)

    p_st = sub.add_parser("status", help="Show run status or list runs")
    p_st.add_argument("run_id", nargs="?", default=None)
    p_st.set_defaults(func=cmd_status)

    p_score = sub.add_parser("score", help="Score a model on a dataset split (same as the Pipeline page)")
    p_score.add_argument("--model", required=True, help="Catalog model id")
    p_score.add_argument("--dataset", required=True, help="Catalog dataset id")
    p_score.add_argument("--split", choices=("gold", "test", "train"), default="gold")
    p_score.add_argument("--runner", default=None, help="oracle | baseline | endpoint | decision")
    p_score.add_argument("--library", default=None, help="Scoring library id")
    p_score.add_argument("--limit", type=int, default=None, help="Row limit; omit for all rows")
    p_score.add_argument("--temperature", type=float, default=None)
    p_score.add_argument("--max-tokens", type=int, default=None)
    p_score.add_argument("--top-p", type=float, default=None)
    p_score.add_argument("--frequency-penalty", type=float, default=None)
    p_score.add_argument("--presence-penalty", type=float, default=None)
    p_score.add_argument(
        "--thinking", choices=("on", "off"), default=None, help="Reasoning models: thinking on or off"
    )
    p_score.add_argument("--concurrency", type=int, default=None, help="Requests in flight during the score")
    p_score.add_argument("--system-prompt", default=None)
    p_score.add_argument("--prompt-id", default=None)
    p_score.add_argument("--judge-model", default=None, help="Served judge for the judge library")
    p_score.add_argument("--decision-adapter", choices=("auto", "none", "reference-choice"), default="auto")
    p_score.add_argument("--token", default=None)
    p_score.add_argument("--base-url", default=MODEL_BASE_URL)
    p_score.set_defaults(func=cmd_score)

    p_dl = sub.add_parser("download-model", help="Download a catalog model at a pinned HF commit")
    p_dl.add_argument("model_id")
    p_dl.set_defaults(func=cmd_download_model)

    p_serve = sub.add_parser("serve", help="Swap the loopback vLLM server to a catalog model")
    p_serve.add_argument("model_id")
    p_serve.add_argument("--timeout", type=float, default=None, help="Seconds to wait for the model to load")
    p_serve.add_argument("--no-wait", action="store_true", help="Return after docker compose up")
    p_serve.set_defaults(func=cmd_serve)

    p_stop = sub.add_parser("stop-serving", help="Stop the loopback vLLM server")
    p_stop.set_defaults(func=cmd_stop_serving)

    p_doc = sub.add_parser(
        "doctor", help="What this machine can run (vLLM, Ollama, endpoints) and what to do next"
    )
    p_doc.add_argument(
        "--probe-docker-gpu",
        action="store_true",
        help="Also start a CUDA container to test Docker GPU access",
    )
    p_doc.set_defaults(func=cmd_doctor)

    p_train = sub.add_parser(
        "train", help="Training runs: list | show | start | resume | experiment | compare | clean"
    )
    train_sub = p_train.add_subparsers(dest="action", required=True)
    train_sub.add_parser("list", help="All training runs, newest first")
    t_show = train_sub.add_parser("show", help="One run: config, status and result")
    t_show.add_argument("run_id")
    t_start = train_sub.add_parser("start", help="Start a run from a config file, or again from a past run")
    source = t_start.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Training config JSON (see docs/reference/schemas.md)")
    source.add_argument("--run", help="Re-run this run's stored config under a new name")
    t_start.add_argument("--stop-server", action="store_true", help="Stop the model server to free the GPU")
    t_resume = train_sub.add_parser(
        "resume", help="Continue a stopped or interrupted run from its checkpoint"
    )
    t_resume.add_argument("run_id")
    t_resume.add_argument("--stop-server", action="store_true")
    t_exp = train_sub.add_parser(
        "experiment",
        help="Run variants of one config one after another (variants, grid, seeds or learning_curve)",
    )
    t_exp.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Training config JSON with variants, grid, seeds or learning_curve",
    )
    t_exp.add_argument("--stop-server", action="store_true")
    t_compare = train_sub.add_parser(
        "compare", help="Compare 2 to 6 runs: settings that differ, results, curves"
    )
    t_compare.add_argument("run_ids", nargs="+")
    t_clean = train_sub.add_parser("clean", help="Delete a run's checkpoints except the best one")
    t_clean.add_argument("run_id")
    t_clean.add_argument("--preview", action="store_true", help="Only measure what would be freed")
    p_train.set_defaults(func=cmd_train)
    p_cr = sub.add_parser("credits", help="Print author signature and license credits")
    p_cr.set_defaults(func=cmd_credits)

    p_host = sub.add_parser("check-host", help="Detect OS/arch/CPU/memory/GPU profile")
    p_host.add_argument(
        "--probe-docker-gpu",
        action="store_true",
        help="Run a Docker GPU probe (may pull an image)",
    )
    p_host.add_argument(
        "--preferred-disk-gb",
        type=float,
        default=0.0,
        help="Advisory free-disk preference in GiB (0 = report only)",
    )
    p_host.add_argument("--json", action="store_true", help="Also print JSON profile")
    p_host.set_defaults(func=cmd_check_host)

    return parser


# Errors we expect from bad input / unreachable servers: show one clean line.
_USER_ERRORS = (
    CliError,
    EndpointError,
    FileNotFoundError,
    ValueError,
    yaml.YAMLError,
    httpx.HTTPError,
    RuntimeError,
)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except _USER_ERRORS as exc:
        if isinstance(exc, httpx.ConnectError):
            print(f"error: could not connect to the endpoint ({exc})", file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        if os.environ.get("DGX_LAB_DEBUG") == "1":
            raise
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
