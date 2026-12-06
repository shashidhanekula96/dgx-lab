# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Score a model × dataset split and store KPI metrics on a frozen run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import re
import signal
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from dgx_lab.campaign_policies import ChatPolicy, ChoicePolicy, campaign_decode
from dgx_lab.catalog import dataset_by_id, list_models, model_by_id
from dgx_lab.checks import check_dataset
from dgx_lab.corpus import load_split
from dgx_lab.endpoints import CHAT_ENGINES, ENDPOINT_ENGINES, adapt_payload, assert_callable, resolve_by_name
from dgx_lab.endpoints import readiness as endpoint_readiness
from dgx_lab.endpoints import resolve as resolve_endpoint
from dgx_lab.energy import PowerSampler
from dgx_lab.episodes import play_episode
from dgx_lab.experiments import repo_root
from dgx_lab.gpu_coordination import release_gpu_transition, reserve_gpu_transition
from dgx_lab.insights import run_insights
from dgx_lab.jev import CHOICE_CAP, JevClient, jev_head_ready
from dgx_lab.jobs import Job, JobCancelled
from dgx_lab.judge import judge_cases
from dgx_lab.judging import apply_judge, judge_mode
from dgx_lab.judging import provenance as judge_provenance
from dgx_lab.kpis import evaluate_kpis, load_kpi_config
from dgx_lab.libraries import get_library, library_for_task, require_library
from dgx_lab.live import LiveTracker
from dgx_lab.monitoring import gpu_snapshot
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.ports import MODEL_BASE_URL
from dgx_lab.prompts import get_prompt, prompt_sha, render
from dgx_lab.public_errors import public_message
from dgx_lab.scoring import aggregate_metrics, case_prompt, score_case, score_pair
from dgx_lab.settings import (
    MAX_CONCURRENCY,
    model_params,
    recorded_generation,
    resolve_settings,
    settings_label,
    validate_generation,
)
from dgx_lab.tracking import create_run, load_cases, load_run, read_json, update_run_status, write_json

RUNNERS = ("oracle", "baseline", "endpoint", "decision")
SPLITS = ("train", "test", "gold")
DECISION_ADAPTERS = ("auto", "none", "reference-choice")
JUDGE_LIBRARY = "judge"
AWAITING_JUDGE = "awaiting_judge"
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_LABEL_LIST = re.compile(
    r"(?:Label exactly one of|exactly one (?:\w+ ){0,2}from):\s*([^\n.]+)",
    re.IGNORECASE,
)
_HTTP_LIMITS = httpx.Limits(max_keepalive_connections=8, max_connections=8)
_STOP_POLL_S = 0.2
_LIVE_INTERVAL_S = 0.5
_SERVED_TTL_S = 5.0
_SERVED_CACHE: tuple[float, str, str, set[str]] | None = None
_LAYA_LOCK = threading.Lock()
_LAYA_AGENTS: dict[tuple[str, str], Any] = {}
_LAYA_RUNTIME: dict[tuple[str, str], dict[str, Any]] = {}


__all__ = [
    "PipelineBusy",
    "PipelineStopped",
    "RUNNERS",
    "check_request",
    "choice_options",
    "decision_text",
    "model_readiness",
    "pipeline_lock",
    "pipeline_progress",
    "request_stop",
    "play_episode",
    "build_chat_request",
    "predict",
    "score_case",
    "score_pair",
    "resolve_runner",
    "run_pipeline",
    "stop_on_cancel",
    "strip_think",
]


class PipelineBusy(RuntimeError):
    """Another pipeline run holds the lab lock."""


class PipelineStopped(RuntimeError):
    """The operator stopped the run before it finished."""


@contextmanager
def pipeline_lock(lab: Path, note: dict[str, Any] | None = None) -> Iterator[None]:
    """One run at a time, including across processes. A dead owner's lock is cleared."""
    path = lab / "records" / "pipeline.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = _acquire_lock(path, note)
    try:
        # After the file lock, so a second run is told a run is in progress rather than that the GPU is busy.
        reserve_gpu_transition("model scoring")
        try:
            yield
        finally:
            release_gpu_transition("model scoring")
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)
        _cancel_path(lab).unlink(missing_ok=True)


def _acquire_lock(path: Path, note: dict[str, Any] | None = None) -> int:
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if _lock_owner_alive(path):
                raise PipelineBusy("a run is already in progress") from None
            path.unlink(missing_ok=True)
            continue
        body = {"pid": os.getpid(), **(note or {})}
        os.write(fd, (json.dumps(body) + "\n").encode())
        return fd
    raise PipelineBusy("a run is already in progress")


def _lock_record(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    if not text:
        return {}
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}
    first = text.splitlines()[0].strip()
    try:
        return {"pid": int(first)}
    except ValueError:
        return {}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if not stat.parent.parent.is_dir():  # no /proc (macOS): ask ps, which also reports zombies
        try:
            state = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return True
        return bool(state) and not state.startswith("Z")
    try:
        text = stat.read_text(encoding="utf-8")
    except OSError:
        return False
    # comm can contain spaces; the state character follows the closing parenthesis.
    tail = text.rsplit(")", 1)[-1].split()
    return bool(tail) and tail[0] != "Z"


def _lock_owner_alive(path: Path) -> bool:
    pid = _lock_record(path).get("pid")
    if not isinstance(pid, int):
        return False
    return _pid_alive(pid)


def _cancel_path(lab: Path) -> Path:
    return lab / "records" / "pipeline.cancel"


def _raise_if_stopped(lab: Path) -> None:
    if _cancel_path(lab).exists():
        raise PipelineStopped("Scoring was stopped.")


def request_stop(root: Path | None = None) -> dict[str, Any]:
    """Ask the scoring loop to stop. A run in another process is signaled."""
    lab = ensure_data_layout(root or data_root())
    cancel = _cancel_path(lab)
    cancel.parent.mkdir(parents=True, exist_ok=True)
    cancel.write_text("stop\n", encoding="utf-8")
    lock = lab / "records" / "pipeline.lock"
    owner = _lock_record(lock).get("pid") if lock.exists() else None
    signaled = False
    if isinstance(owner, int) and owner > 1 and owner != os.getpid() and _lock_owner_alive(lock):
        try:
            os.kill(owner, signal.SIGTERM)
            signaled = True
            for _ in range(20):
                if not _lock_owner_alive(lock):
                    break
                time.sleep(0.1)
            if _lock_owner_alive(lock):
                os.kill(owner, signal.SIGKILL)
        except PermissionError:
            signaled = False
    if lock.exists() and not _lock_owner_alive(lock):
        lock.unlink(missing_ok=True)
        clear_progress(lab)
        cancel.unlink(missing_ok=True)
    view = pipeline_progress(root)
    view["stop_requested"] = cancel.exists()
    view["signaled"] = signaled
    return view


def _progress_path(lab: Path) -> Path:
    return lab / "records" / "pipeline.progress.json"


def write_progress(lab: Path, payload: dict[str, Any]) -> None:
    path = _progress_path(lab)
    now = datetime.now(UTC).isoformat()
    started = payload.get("started_at")
    if not started and path.exists():
        previous = read_json(path)
        if isinstance(previous, dict) and previous.get("started_at"):
            started = previous["started_at"]
    body = {**payload, "active": True, "started_at": started or now, "updated_at": now}
    write_json(path, body)


def clear_progress(lab: Path) -> None:
    _progress_path(lab).unlink(missing_ok=True)


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _idle_progress() -> dict[str, Any]:
    return {
        "active": False,
        "phase": "idle",
        "done": 0,
        "total": 0,
        "message": "No experiment is scoring.",
        "elapsed_s": None,
        "cases_per_s": None,
        "eta_s": None,
    }


def _progress_view(data: dict[str, Any], *, phase: str) -> dict[str, Any]:
    now = datetime.now(UTC)
    started = _parse_time(data.get("started_at"))
    elapsed = round((now - started).total_seconds(), 3) if started else None
    done = int(data.get("done") or 0)
    total = int(data.get("total") or 0)
    rate = round(done / elapsed, 3) if elapsed and elapsed > 0 and done else None
    remaining = max(total - done, 0)
    if rate and remaining:
        eta: float | None = round(remaining / rate, 3)
    elif total and done >= total:
        eta = 0.0
    else:
        eta = None
    model_id = data.get("model_id")
    dataset_id = data.get("dataset_id")
    if model_id and dataset_id:
        verb = "Judging" if phase == "judging" else "Scoring"
        message = f"{verb} {model_id} on {dataset_id}."
    else:
        message = str(data.get("message") or "A score is running.")
    view = {
        **data,
        "active": True,
        "phase": phase,
        "done": done,
        "total": total,
        "elapsed_s": elapsed,
        "cases_per_s": rate,
        "eta_s": eta,
        "message": message,
    }
    return view


def _file_started(path: Path) -> str | None:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, UTC).isoformat()


def pipeline_progress(root: Path | None = None) -> dict[str, Any]:
    """Live scoring counter. Idle once the run lock is released."""
    lab = ensure_data_layout(root or data_root())
    lock = lab / "records" / "pipeline.lock"
    if not (lock.exists() and _lock_owner_alive(lock)):
        return _idle_progress()
    record = _lock_record(lock)
    raw = read_json(_progress_path(lab)) if _progress_path(lab).exists() else None
    if isinstance(raw, dict) and raw.get("active"):
        phase = raw.get("phase") if raw.get("phase") in {"starting", "scoring", "judging"} else "scoring"
        view = _progress_view(raw, phase=str(phase))
        view["pid"] = record.get("pid")
        view["stop_requested"] = _cancel_path(lab).exists()
        return view
    started = _file_started(lock)
    pid = record.get("pid")
    holding = {
        "active": True,
        "done": 0,
        "total": 0,
        "pid": pid,
        "model_id": record.get("model_id"),
        "dataset_id": record.get("dataset_id"),
        "split": record.get("split"),
        "runner": record.get("runner"),
        "row_limit": record.get("row_limit"),
        "started_at": started,
        "message": f"A score is running in process {pid}." if pid else "A score is running.",
        "stop_requested": _cancel_path(lab).exists(),
    }
    if record.get("model_id") and record.get("dataset_id"):
        view = _progress_view(holding, phase="starting")
        view["stop_requested"] = holding["stop_requested"]
        return view
    elapsed = None
    parsed = _parse_time(started)
    if parsed is not None:
        elapsed = round((datetime.now(UTC) - parsed).total_seconds(), 3)
    holding["elapsed_s"] = elapsed
    holding["cases_per_s"] = None
    holding["eta_s"] = None
    holding["phase"] = "starting"
    return holding


def _apply_limit(rows: list[dict[str, Any]], limit: int | None) -> tuple[list[dict[str, Any]], int | None]:
    if limit is None:
        return rows, None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    return rows[:limit], limit


def resolve_runner(model: dict[str, Any], runner: str | None) -> str:
    """Attach the runner from the model engine. Oracle and baseline load nothing."""
    if runner in {"oracle", "baseline"}:
        return runner
    engine = str(model.get("engine") or "")
    model_id = str(model.get("id") or "model")
    if engine == "vllm-decision" or not model.get("attachable"):
        if engine == "vllm-decision":
            raise ValueError("decision head not wired")
        raise ValueError(f"{model_id} is not attachable")
    expected = "decision" if engine in {"laya", "jev"} else "endpoint" if engine in CHAT_ENGINES else None
    if expected is None:
        raise ValueError(f"{model_id} is not attachable")
    if runner in {None, "", expected}:
        return expected
    raise ValueError(f"{model_id} attaches {expected}, not {runner}")


def strip_think(text: str) -> str:
    """The answer after the reasoning. DeepSeek-R1 templates open ``<think>`` in the prompt, so the reply may
    hold only the closing tag; everything before it is reasoning."""
    text = _THINK.sub("", text, count=1)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def choice_options(prompt: str) -> list[str]:
    match = _LABEL_LIST.search(prompt)
    if not match:
        return []
    return [part.strip() for part in match.group(1).split(",") if part.strip()]


def decision_text(task: str, answer: dict[str, Any]) -> str:
    if task == "probability":
        value = answer.get("noul")
        if value is None:
            raise ValueError("decision model returned no probability")
        return f"{float(value):.3f}"
    choice = str(answer.get("choice") or "")
    if not choice:
        raise ValueError("decision model returned no label")
    return choice


def _mean_probability(dataset_id: str, root: Path | None) -> str:
    try:
        train = load_split(dataset_id, "train", root)
    except FileNotFoundError:
        return "0.000"
    values = []
    for row in train:
        try:
            values.append(float(row.get("reference")))
        except (TypeError, ValueError):
            continue
    if not values:
        return "0.000"
    return f"{sum(values) / len(values):.3f}"


def _majority_reference(dataset_id: str, root: Path | None) -> str:
    try:
        train = load_split(dataset_id, "train", root)
    except FileNotFoundError:
        return ""
    labels = [str(row.get("reference") or "") for row in train if row.get("reference")]
    if not labels:
        return ""
    return Counter(labels).most_common(1)[0][0]


def build_chat_request(
    row: dict[str, Any],
    *,
    model: str,
    max_tokens: int = 128,
    stop: list[str] | None = None,
    disable_thinking: bool = False,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """The chat-completions body an endpoint run sends for one row. Concurrency never reaches the model.

    A row with ``tools`` offers them natively (``tool_mode: native``, the server parses calls) or, by default,
    describes them in the system prompt and asks for a JSON list of calls.
    """
    tools = row.get("tools") or None
    native = bool(tools) and row.get("tool_mode") == "native"
    if tools and not native:
        system_prompt = "\n\n".join(part for part in (system_prompt, tool_instructions(tools)) if part)
    payload: dict[str, Any] = {
        "model": model,
        "messages": ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        + (row.get("messages") or []),
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if native:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    sampling = model_params(dict(generation or {}))
    thinking = sampling.pop("thinking", None)
    payload.update(sampling)
    if stop:
        payload["stop"] = stop
    if disable_thinking or thinking is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def tool_instructions(tools: list[dict[str, Any]]) -> str:
    """The prompt-mode stand-in for native tools: the schemas, and the one reply shape the scorer reads."""
    return (
        "You can call these functions:\n"
        + json.dumps(tools, ensure_ascii=False, sort_keys=True)
        + '\nReply with only a JSON list of calls, [{"name": "<function>", "arguments": {...}}, ...]. '
        "Use one entry per call. Reply [] when no function fits the request."
    )


def calls_text(tool_calls: list[dict[str, Any]]) -> str:
    """Native ``message.tool_calls`` as the canonical JSON list the tool scorer reads."""
    out = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        arguments: Any = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                pass
        out.append({"name": function.get("name"), "arguments": arguments})
    return json.dumps(out, ensure_ascii=False, sort_keys=True)


def request_example(payload: dict[str, Any]) -> dict[str, Any]:
    """Messages and params exactly as sent. The bearer token lives in a header, never here."""
    return {
        "messages": payload.get("messages") or [],
        "params": {key: value for key, value in payload.items() if key != "messages"},
    }


def endpoint_completion(
    row: dict[str, Any],
    *,
    model: str,
    base_url: str,
    token: str,
    max_tokens: int = 128,
    strip_reasoning: bool = False,
    client: httpx.Client | None = None,
    stop: list[str] | None = None,
    disable_thinking: bool = False,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    started: float | None = None,
) -> dict[str, Any]:
    """One chat completion: final text, the unstripped text, latency, token counts and the request."""
    started = time.perf_counter() if started is None else started
    assert_callable(base_url)
    if not token:
        raise ValueError("DGX_LAB_API_TOKEN is required for the endpoint runner")
    payload = build_chat_request(
        row,
        model=model,
        max_tokens=max_tokens,
        stop=stop,
        disable_thinking=disable_thinking,
        generation=generation,
        system_prompt=system_prompt,
    )
    adapt_payload(base_url, payload)

    def _post(http: httpx.Client) -> dict[str, Any]:
        response = http.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    if client is not None:
        body = _post(client)
    else:
        with httpx.Client(timeout=120.0, limits=_HTTP_LIMITS) as http:
            body = _post(http)
    message = body["choices"][0]["message"]
    raw = str(message.get("content") or "")
    text = strip_think(raw) if strip_reasoning else raw
    if message.get("tool_calls"):
        text = calls_text(message["tool_calls"])
    usage = body.get("usage") or {}
    raw_tokens = usage.get("completion_tokens")
    raw_prompt = usage.get("prompt_tokens")
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "text": text,
        "raw": raw,
        "latency_ms": latency_ms,
        "completion_tokens": int(raw_tokens) if raw_tokens is not None else None,
        "prompt_tokens": int(raw_prompt) if raw_prompt is not None else None,
        "request": request_example(payload),
    }


def predict(
    runner: str,
    row: dict[str, Any],
    *,
    dataset_id: str,
    model: str,
    root: Path | None,
    base_url: str,
    token: str,
    max_tokens: int = 128,
    strip_reasoning: bool = False,
    client: httpx.Client | None = None,
    stop: list[str] | None = None,
    disable_thinking: bool = False,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> tuple[str, float] | tuple[str, float, int | None] | tuple[str, float, int | None, int | None]:
    if runner == "decision":
        raise ValueError("decision runner is attached by run_pipeline")
    if runner not in {"oracle", "baseline", "endpoint"}:
        raise ValueError(f"Unknown runner: {runner}")
    started = time.perf_counter()
    if runner == "oracle":
        text = str(row.get("reference") or "")
    elif runner == "baseline":
        task = str(row.get("task") or "")
        if task in {"categorize", "route"}:
            text = _majority_reference(dataset_id, root)
        elif task == "probability":
            text = _mean_probability(dataset_id, root)
        elif task == "summarize":
            content = str((row.get("messages") or [{}])[0].get("content") or "")
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            text = lines[-1][:240] if lines else ""
        elif task == "instruct":
            text = "ok"
        elif task == "toolcall":
            text = '{"name":"noop","arguments":{}}'
        else:
            text = ""
    else:
        out = endpoint_completion(
            row,
            model=model,
            base_url=base_url,
            token=token,
            max_tokens=max_tokens,
            strip_reasoning=strip_reasoning,
            client=client,
            stop=stop,
            disable_thinking=disable_thinking,
            generation=generation,
            system_prompt=system_prompt,
            started=started,
        )
        return out["text"], out["latency_ms"], out["completion_tokens"], out["prompt_tokens"]
    latency_ms = (time.perf_counter() - started) * 1000.0
    return text, latency_ms


_BUILTIN_PREDICT = predict


def _http_limits(concurrency: int) -> httpx.Limits:
    """The shared client must allow every request in flight at once."""
    if concurrency <= _HTTP_LIMITS.max_connections:
        return _HTTP_LIMITS
    bounded = min(concurrency, MAX_CONCURRENCY)
    return httpx.Limits(max_keepalive_connections=bounded, max_connections=bounded)


def _endpoint_client(concurrency: int) -> httpx.Client:
    return httpx.Client(timeout=120.0, limits=_http_limits(concurrency))


def _predict_parallel(
    rows: list[dict[str, Any]],
    predict_row: Callable[[dict[str, Any]], Any],
    *,
    workers: int,
    lab: Path,
    on_done: Callable[[int], None],
) -> list[Any]:
    """Predictions in case order with ``workers`` requests in flight. A stop or any error cancels the rest."""
    results: list[Any] = [None] * len(rows)
    failed = threading.Event()

    def guarded(row: dict[str, Any]) -> Any:
        # Workers stop taking rows as soon as one request fails, even before the main thread sees it.
        if failed.is_set():
            return None
        try:
            return predict_row(row)
        except BaseException:
            failed.set()
            raise

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="score")
    futures: dict[Future[Any], int] = {pool.submit(guarded, row): index for index, row in enumerate(rows)}
    pending = set(futures)
    done = 0
    try:
        while pending:
            _raise_if_stopped(lab)
            finished, pending = wait(pending, timeout=_STOP_POLL_S, return_when=FIRST_COMPLETED)
            for future in sorted(finished, key=lambda item: item.exception() is None):
                results[futures[future]] = future.result()  # a failed request raises here first
                done += 1
            if finished:
                on_done(done)
    finally:
        # Queued requests are cancelled; the few already in flight finish, so the server is idle when the lock frees.
        pool.shutdown(wait=True, cancel_futures=True)
    return results


def _unpack_prediction(result: Any) -> tuple[str, float, int | None, int | None]:
    if isinstance(result, tuple) and len(result) >= 4:
        raw_tokens = result[2]
        raw_prompt = result[3]
        tokens = None if raw_tokens is None else int(raw_tokens)
        prompt = None if raw_prompt is None else int(raw_prompt)
        return str(result[0]), float(result[1]), tokens, prompt
    if isinstance(result, tuple) and len(result) >= 3:
        raw_tokens = result[2]
        tokens = None if raw_tokens is None else int(raw_tokens)
        return str(result[0]), float(result[1]), tokens, None
    text, latency = result
    return str(text), float(latency), None, None


def _gates_for_library(kpi_config: dict[str, Any], library: dict[str, Any]) -> dict[str, Any]:
    allowed = set(library.get("gates") or [])
    gates = {name: spec for name, spec in (kpi_config.get("gates") or {}).items() if name in allowed}
    return {**kpi_config, "gates": gates}


def _label_inventory(dataset_id: str, root: Path) -> list[str]:
    try:
        train = load_split(dataset_id, "train", root)
    except FileNotFoundError:
        return []
    seen: list[str] = []
    for row in train:
        label = str(row.get("reference") or "")
        if label and label not in seen:
            seen.append(label)
    return seen


def _decision_questions(task: str, prompt: str, options: list[str]) -> dict[str, Any]:
    if task == "probability":
        return {"lab": {"type": "noul", "instructions": prompt}}
    if not options:
        raise ValueError("decision runner needs choice options")
    return {
        "lab": {
            "type": "choice",
            "instructions": prompt,
            "criteria": {option: option for option in options},
        }
    }


def _served_ids(base_url: str, token: str) -> set[str]:
    assert_callable(base_url)
    global _SERVED_CACHE
    now = time.monotonic()
    cached = _SERVED_CACHE
    if cached and now - cached[0] < _SERVED_TTL_S and cached[1] == base_url and cached[2] == token:
        return cached[3]
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{base_url.rstrip('/')}/v1/models", headers=headers)
            response.raise_for_status()
            body = response.json()
    except httpx.HTTPError as exc:
        raise ValueError("model server is not reachable") from exc
    names = {str(item.get("id")) for item in body.get("data") or [] if isinstance(item, dict)}
    _SERVED_CACHE = (now, base_url, token, names)
    return names


def _jev_aliases(model: dict[str, Any]) -> set[str]:
    served_name = str(model.get("served_name") or "jev-decision")
    local = Path(str(model.get("local_dir") or ""))
    repo = str(model.get("repo") or "")
    aliases = {served_name, str(model.get("id") or ""), "jev-decision"}
    if local.name:
        aliases.add(local.name)
    if repo:
        aliases.add(repo)
        aliases.add(repo.rsplit("/", 1)[-1])
    return {item for item in aliases if item}


def _jev_is_served(model: dict[str, Any], served: set[str]) -> bool:
    return bool(_jev_aliases(model) & served)


def _assert_served(base_url: str, token: str, served_name: str) -> None:
    if not token:
        raise ValueError("DGX_LAB_API_TOKEN is not set")
    names = _served_ids(base_url, token)
    if served_name not in names and f"{served_name}:latest" not in names:
        raise ValueError(f"{served_name} is not being served")


def model_readiness(
    *,
    root: Path | None = None,
    base_url: str = MODEL_BASE_URL,
    token: str = "",
) -> dict[str, Any]:
    """Whether each catalog model can be scored right now, and why not."""
    lab = ensure_data_layout(root or data_root())
    token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
    served: set[str] | None = None
    endpoint_error: str | None = None
    if not token:
        endpoint_error = "DGX_LAB_API_TOKEN is not set"
    else:
        try:
            served = _served_ids(base_url, token)
        except ValueError as exc:
            endpoint_error = public_message(exc, "the model server is not reachable")
    rows: list[dict[str, Any]] = []
    for model in list_models(lab_root=lab):
        engine = str(model.get("engine") or "")
        attachable = bool(model.get("attachable"))
        served_name = str(model.get("served_name") or model["id"])
        serving = False
        blocker: str | None = None
        if not attachable:
            blocker = f"{model['id']} is not attachable"
        elif engine == "laya":
            if not model.get("installed"):
                blocker = f"{model['id']} weights are not installed"
            elif importlib.util.find_spec("laya") is None:
                blocker = "laya is not installed. Run uv sync --extra decision"
            else:
                serving = True
        elif engine == "jev":
            if not model.get("installed"):
                blocker = f"{model['id']} weights are not installed"
            elif not jev_head_ready(str(model.get("local_dir") or "")):
                blocker = f"{model['id']} decision head is missing"
            elif endpoint_error:
                blocker = endpoint_error
            elif served is not None and _jev_is_served(model, served):
                serving = True
            else:
                blocker = f"{served_name} is not being served"
        elif engine == "vllm":
            if endpoint_error:
                blocker = endpoint_error
            elif served is not None and served_name in served:
                serving = True
            else:
                blocker = f"{served_name} is not being served"
        elif engine in ENDPOINT_ENGINES:
            serving, blocker = endpoint_readiness(model)
        else:
            blocker = f"{model['id']} is not attachable"
        expected = "decision" if engine in {"laya", "jev"} else "endpoint" if engine in CHAT_ENGINES else None
        rows.append(
            {
                "model_id": model["id"],
                "attachable": attachable,
                "engine": engine,
                "installed": bool(model.get("installed")),
                "served_name": served_name,
                "expected_runner": expected,
                "serving": serving,
                "blocker": blocker,
            }
        )
    return {"token_set": bool(token), "models": rows}


def _decision_stats(samples: list[float]) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    mean_decision = sum(samples) / len(samples)
    ordered = sorted(samples)

    def pct(q: float) -> float:
        rank = q * (len(ordered) - 1)
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)

    return mean_decision, pct(0.50), pct(0.95)


def _life_metrics(played: dict[str, Any]) -> dict[str, Any]:
    steps = int(played.get("steps") or played.get("survival_steps") or 0)
    invalid = int(played.get("invalid_actions") or 0)
    invalid_rate = (invalid / steps) if steps else 0.0
    samples = [float(item) for item in played.get("decision_latencies") or []]
    mean_decision, p50, p95 = _decision_stats(samples)
    latency_ms = float(played.get("latency_ms") or 0.0)
    seconds = latency_ms / 1000.0
    tokens = int(played.get("completion_tokens") or 0)
    survival = int(played.get("survival_steps") or steps)
    return {
        "episode_return": float(played.get("episode_return") or 0.0),
        "invalid_action_rate": invalid_rate,
        "legal_action_rate": 1.0 - invalid_rate,
        "format_ok": bool(played.get("format_ok")),
        "tokens_per_second": (tokens / seconds) if seconds > 0 and tokens else 0.0,
        "steps_per_second": (survival / seconds) if seconds > 0 and survival else 0.0,
        "time_to_first_action_ms": samples[0] if samples else 0.0,
        "mean_decision_latency_ms": mean_decision,
        "p50_decision_latency_ms": p50,
        "p95_decision_latency_ms": p95,
        "completion_tokens": played.get("completion_tokens"),
        "prompt_tokens": played.get("prompt_tokens"),
    }


def _chat_complete(
    *,
    dataset_id: str,
    served: str,
    lab: Path,
    base_url: str,
    token: str,
    decode: dict[str, Any],
    call: Callable[..., Any],
    runner: str = "endpoint",
    extra_http: dict[str, Any] | None = None,
) -> Callable[[str, str], tuple[str, float, int | None, int | None]]:
    extra = extra_http or {}

    def complete(system: str, brief: str) -> tuple[str, float, int | None, int | None]:
        fake = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": brief},
            ],
            "task": "decide",
        }
        return _unpack_prediction(
            call(
                runner,
                fake,
                dataset_id=dataset_id,
                model=served,
                root=lab,
                base_url=base_url,
                token=token,
                max_tokens=int(decode["max_tokens"]),
                strip_reasoning=bool(decode["strip_reasoning"]),
                stop=decode["stop"],
                disable_thinking=bool(decode["disable_thinking"]),
                **extra,
            )
        )

    return complete


def _cached_laya(local_dir: str, subfolder: str) -> Any:
    key = (local_dir, subfolder)
    with _LAYA_LOCK:
        held = _LAYA_AGENTS.get(key)
        if held is not None:
            return held
        requested_device = _laya_device()
        loaded = _load_laya(local_dir, subfolder)
        entered = loaded.__enter__() if hasattr(loaded, "__enter__") else loaded
        agent = loaded if entered is None else entered
        actual_device = _laya_agent_device(agent)
        if (
            requested_device == "cuda"
            and actual_device != "cuda"
            and os.environ.get("DGX_LAB_ALLOW_LAYA_CPU") != "1"
        ):
            try:
                if hasattr(loaded, "__exit__"):
                    loaded.__exit__(None, None, None)
                elif hasattr(loaded, "close"):
                    loaded.close()
            except Exception:
                pass
            raise RuntimeError(
                "Laya could not load on CUDA and fell back to CPU, which makes Snake moves much slower. "
                "Stop the served model or other GPU work and retry. Set DGX_LAB_ALLOW_LAYA_CPU=1 to allow CPU play."
            )
        _LAYA_AGENTS[key] = agent
        _LAYA_RUNTIME[key] = {
            "device": actual_device,
            "requested_device": requested_device,
            "fallback_reason": (
                getattr(agent, "last_fallback_reason", None)
                or "CUDA loading fell back to CPU, likely because GPU memory was unavailable"
            )
            if actual_device == "cpu" and requested_device == "cuda"
            else None,
        }
        return agent


def _laya_agent_device(agent: Any) -> str:
    device = getattr(agent, "device", None)
    return str(getattr(device, "type", device or "unknown"))


def laya_runtime_status(local_dir: str, subfolder: str = "") -> dict[str, Any] | None:
    """Runtime device for a model already loaded by this process."""
    with _LAYA_LOCK:
        status = _LAYA_RUNTIME.get((local_dir, subfolder))
        return dict(status) if status else None


def clear_laya_cache() -> int:
    """Unload cached decision agents so a later load can use newly available GPU memory."""
    with _LAYA_LOCK:
        agents = list(_LAYA_AGENTS.values())
        _LAYA_AGENTS.clear()
        _LAYA_RUNTIME.clear()
        for agent in agents:
            try:
                if hasattr(agent, "__exit__"):
                    agent.__exit__(None, None, None)
                elif hasattr(agent, "close"):
                    agent.close()
            except Exception:
                pass
        return len(agents)


def _laya_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_laya(local_dir: str, subfolder: str) -> Any:
    # Optional extra. Importing laya pulls torch, so oracle and baseline runs do not.
    os.environ.setdefault("USE_TF", "0")
    import laya

    kwargs: dict[str, Any] = {"device": _laya_device()}
    if subfolder:
        kwargs["subfolder"] = subfolder
    return laya.load(local_dir, **kwargs)


def _score_decision(
    model: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    task: str,
    dataset_id: str,
    lab: Path,
    decider: Callable[[dict[str, Any]], str] | None,
    base_url: str,
    token: str,
    decision_adapter: str = "auto",
    on_row: Callable[[int, int], None] | None = None,
) -> list[tuple[str, float, int, int | None]]:
    total = len(rows)

    def _tick(done: int) -> None:
        if on_row is not None:
            on_row(done, total)

    if decider is not None:
        scored_test: list[tuple[str, float, int, int | None]] = []
        for index, row in enumerate(rows):
            _raise_if_stopped(lab)
            started = time.perf_counter()
            scored_test.append((decider(row), (time.perf_counter() - started) * 1000.0, 1, None))
            _tick(index + 1)
        return scored_test
    if not model.get("installed"):
        raise ValueError(f"{model['id']} weights are not installed")
    native_task = task in {"categorize", "route", "probability"}
    if not native_task and decision_adapter != "reference-choice":
        raise ValueError(f"decision runner cannot score task {task!r} without the reference-choice adapter")
    inventory = _label_inventory(dataset_id, lab)
    distractors: list[str] = []
    if not native_task:
        train_rows = load_split(dataset_id, "train", lab)
        distractors = list(
            dict.fromkeys(
                str(row.get("reference") or "") for row in train_rows if str(row.get("reference") or "")
            )
        )
        if len(distractors) < 2:
            raise ValueError(
                f"{dataset_id} needs at least two distinct training references for reference-choice"
            )
    engine = str(model.get("engine") or "")
    if engine == "jev":
        if not token:
            raise ValueError("DGX_LAB_API_TOKEN is not set")
        agent: Any = JevClient(
            str(model["local_dir"]),
            base_url=base_url,
            token=token,
            served_name=str(model.get("served_name") or "jev-decision"),
        )
        ctx: Any = nullcontext()
    else:
        agent = _cached_laya(str(model["local_dir"]), str(model.get("subfolder") or ""))
        ctx = nullcontext()
    scored: list[tuple[str, float, int, int | None]] = []
    with ctx:
        for index, row in enumerate(rows):
            _raise_if_stopped(lab)
            prompt = case_prompt(row)
            candidate_map: dict[str, str] = {}
            if not native_task:
                correct = str(row.get("reference") or "")
                wrong = [value for value in distractors if value != correct]
                seed = int.from_bytes(hashlib.sha256(str(row.get("id", index)).encode()).digest()[:8], "big")
                random.Random(seed).shuffle(wrong)
                candidates = [correct, *wrong[:3]]
                random.Random(seed ^ 0x9E3779B97F4A7C15).shuffle(candidates)
                candidate_map = {
                    chr(ord("A") + position): candidate for position, candidate in enumerate(candidates)
                }
                options = list(candidate_map)
                instructions = (
                    f"Dataset task: {task}. Select the candidate answer that best answers the request.\n"
                    f"Request:\n{prompt}\nCandidates:\n"
                    + "\n".join(f"{key}) {value}" for key, value in candidate_map.items())
                )
                questions = {
                    "lab": {
                        "type": "choice",
                        "instructions": instructions,
                        "criteria": {key: key for key in options},
                    }
                }
            else:
                options = choice_options(prompt) or inventory
                questions = _decision_questions(task, prompt, options)
            if engine == "jev" and task != "probability" and len(options) > CHOICE_CAP:
                raise ValueError(f"JEV choice supports at most {CHOICE_CAP} options")
            started = time.perf_counter()
            payload = agent.predict(prompt, questions)
            answer = (payload.get("answers") or {}).get("lab") or {}
            text = decision_text(task, answer)
            if candidate_map:
                if text not in candidate_map:
                    raise ValueError(f"decision model selected unknown candidate {text!r}")
                text = candidate_map[text]
            raw_completion = payload.get("completion_tokens")
            raw_prompt = payload.get("prompt_tokens")
            completion_tokens = int(raw_completion) if raw_completion is not None else 1
            prompt_tokens = int(raw_prompt) if raw_prompt is not None else None
            scored.append((text, (time.perf_counter() - started) * 1000.0, completion_tokens, prompt_tokens))
            _tick(index + 1)
    return scored


ENERGY_KEYS = ("energy_j", "mean_power_w", "peak_mem_gb", "j_per_1k_tokens")


def check_request(
    *,
    model_id: str,
    dataset_id: str,
    split: str = "gold",
    runner: str | None = None,
    library_id: str | None = None,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    decision_adapter: str = "auto",
    prompt_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Checks that need no model server: split, model, runner, dataset, library and prompt template."""
    if split not in SPLITS:
        raise ValueError("split must be train, test, or gold")
    if decision_adapter not in DECISION_ADAPTERS:
        raise ValueError("decision_adapter must be auto, none, or reference-choice")
    model = model_by_id(model_id, lab_root=root)
    resolved = resolve_runner(model, runner)
    if (generation or system_prompt) and resolved != "endpoint":
        raise ValueError("generation settings and system_prompt require the endpoint runner")
    validate_generation(dict(generation or {}))
    dataset = dataset_by_id(dataset_id, lab_root=root)
    task = str(dataset.get("task") or "")
    library = require_library(library_id, task) if library_id else library_for_task(task)
    if prompt_id:
        if resolved != "endpoint":
            raise ValueError("prompt templates require the endpoint runner")
        if system_prompt:
            raise ValueError("use prompt_id or system_prompt, not both")
    settings = resolve_settings(
        model,
        generation=generation,
        system_prompt=system_prompt,
        prompt_id=prompt_id,
        runner=resolved,
        task=task,
    )
    validate_generation(settings["generation"])
    prompt: dict[str, Any] | None = None
    if settings["prompt_id"]:
        prompt = get_prompt(settings["prompt_id"])
        if prompt["task"] != task:
            raise ValueError(
                f"prompt {prompt['id']} is for task {prompt['task']}, but {dataset_id} is {task}"
            )
    return {
        "model": model,
        "runner": resolved,
        "dataset": dataset,
        "task": task,
        "library": library,
        "prompt": prompt,
        "settings": settings,
    }


def _serving_name(lab: Path) -> str | None:
    from dgx_lab.model_server import read_serving

    record = read_serving(lab)
    if not record.get("model_id"):
        return None
    return str(record.get("served_name") or record["model_id"])


def _provenance(model_id: str, lab: Path) -> dict[str, Any]:
    """Model revision, vLLM image, git commit and load time. Any missing piece is None."""
    from dgx_lab.model_server import lab_provenance, read_serving

    out: dict[str, Any] = {"model_revision": None, "vllm_image": None, "git_commit": None, "load_s": None}
    try:
        out.update(lab_provenance(model_id))
    except Exception:  # noqa: BLE001 - provenance never blocks a run
        pass
    try:
        record = read_serving(lab)
    except Exception:  # noqa: BLE001
        record = {}
    if record.get("model_id") == model_id and isinstance(record.get("load_s"), (int, float)):
        out["load_s"] = record["load_s"]
    return out


def endpoint_generation(
    runner: str, model: dict[str, Any], generation: dict[str, Any] | None
) -> dict[str, Any]:
    """Effective decode settings of an endpoint run, concurrency included. Other runners send none."""
    return resolve_settings(model, generation=generation, runner=runner)["generation"]


def config_sha(
    *,
    generation: dict[str, Any],
    system_prompt: str | None,
    judge_model: str | None,
    decision_adapter: str,
) -> str:
    """Hash of the run settings that change scores but are not in the comparable key.

    Whole floats hash as ints, so ``temperature 0`` and ``0.0`` are one setting however it was chosen.
    """
    canonical = {
        key: int(value) if isinstance(value, float) and value.is_integer() else value
        for key, value in recorded_generation(generation).items()
    }
    payload = {
        "generation": canonical,
        "system_prompt": system_prompt or "",
        "judge_model": judge_model,
        "decision_adapter": decision_adapter,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@contextmanager
def stop_on_cancel(job: Job, root: Path | None = None, interval_s: float = 0.25) -> Iterator[None]:
    """While the block runs, a cancelled job stops the score this process is running."""
    lab = ensure_data_layout(root or data_root())
    lock = lab / "records" / "pipeline.lock"
    done = threading.Event()

    def watch() -> None:
        while not done.wait(interval_s):
            if job.cancelled and _lock_record(lock).get("pid") == os.getpid():
                request_stop(lab)

    thread = threading.Thread(target=watch, name=f"stop-{job.id}", daemon=True)
    thread.start()
    try:
        yield
    except PipelineStopped as exc:
        # Cancelling the job or pressing Stop on the live-run banner both end the whole job.
        raise JobCancelled(f"{job.kind} job {job.id} stopped") from exc
    finally:
        done.set()
        thread.join(timeout=2)


def run_pipeline(
    *,
    model_id: str,
    dataset_id: str,
    split: str = "gold",
    runner: str | None = None,
    library_id: str | None = None,
    limit: int | None = None,
    root: Path | None = None,
    base_url: str = MODEL_BASE_URL,
    token: str = "",
    served_model: str | None = None,
    predictor: Callable[..., Any] | None = None,
    decider: Callable[[dict[str, Any]], str] | None = None,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    decision_adapter: str = "auto",
    prompt_id: str | None = None,
    judge_model: str | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    defer_judge: bool = False,
) -> dict[str, Any]:
    """Freeze a run, score the split, apply KPI gates, and store metrics.

    ``defer_judge`` saves predictions without the judge pass (status ``awaiting_judge``), so an eval suite can
    serve every candidate first and then swap to ``judge_model`` once for :func:`rejudge_run`.
    """
    if split not in SPLITS:
        raise ValueError("split must be train, test, or gold")
    if decision_adapter not in DECISION_ADAPTERS:
        raise ValueError("decision_adapter must be auto, none, or reference-choice")
    lab = ensure_data_layout(root or data_root())
    with pipeline_lock(
        lab,
        note={
            "model_id": model_id,
            "dataset_id": dataset_id,
            "split": split,
            "runner": runner,
            "row_limit": limit,
        },
    ):
        return _run_locked(
            model_id=model_id,
            dataset_id=dataset_id,
            split=split,
            runner=runner,
            library_id=library_id,
            limit=limit,
            lab=lab,
            base_url=base_url,
            token=token,
            served_model=served_model,
            predictor=predictor,
            decider=decider,
            generation=generation,
            system_prompt=system_prompt,
            decision_adapter=decision_adapter,
            prompt_id=prompt_id,
            judge_model=judge_model,
            on_progress=on_progress,
            defer_judge=defer_judge,
        )


def _run_locked(
    *,
    model_id: str,
    dataset_id: str,
    split: str,
    runner: str | None,
    library_id: str | None,
    limit: int | None,
    lab: Path,
    base_url: str,
    token: str,
    served_model: str | None,
    predictor: Callable[..., Any] | None,
    decider: Callable[[dict[str, Any]], str] | None,
    generation: dict[str, Any] | None,
    system_prompt: str | None,
    decision_adapter: str,
    prompt_id: str | None,
    judge_model: str | None,
    on_progress: Callable[[int, int, str], None] | None,
    defer_judge: bool = False,
) -> dict[str, Any]:
    from dgx_lab.model_server import serving_busy

    busy = serving_busy()
    if busy:
        raise PipelineBusy(busy)
    if not token:
        token = os.environ.get("DGX_LAB_API_TOKEN", "")
    _cancel_path(lab).unlink(missing_ok=True)

    def progress(payload: dict[str, Any]) -> None:
        write_progress(lab, payload)
        if on_progress is not None:
            on_progress(
                int(payload.get("done") or 0),
                int(payload.get("total") or 0),
                str(payload.get("phase") or "scoring"),
            )

    progress(
        {
            "active": True,
            "phase": "starting",
            "done": 0,
            "total": 0,
            "model_id": model_id,
            "dataset_id": dataset_id,
            "split": split,
            "runner": runner,
            "row_limit": limit,
        },
    )
    plan = check_request(
        model_id=model_id,
        dataset_id=dataset_id,
        split=split,
        runner=runner,
        library_id=library_id,
        generation=generation,
        system_prompt=system_prompt,
        decision_adapter=decision_adapter,
        prompt_id=prompt_id,
        root=lab,
    )
    model, runner, task, library, prompt = (
        plan["model"],
        plan["runner"],
        plan["task"],
        plan["library"],
        plan["prompt"],
    )
    settings = plan["settings"]
    system_prompt = settings["system_prompt"] or None
    prompt_id = settings["prompt_id"]
    decision_adapter_used = (
        "reference-choice"
        if runner == "decision" and task not in {"categorize", "route", "probability", "decide"}
        else "native"
        if runner == "decision"
        else "not-applicable"
    )
    data_report = check_dataset(dataset_id, lab)
    if not data_report["ok"]:
        raise ValueError(data_report["summary"])
    rows = load_split(dataset_id, split, lab)
    if not rows:
        raise ValueError(f"{dataset_id}/{split} is empty")
    full_n = len(rows)
    rows, row_limit = _apply_limit(rows, limit)
    if row_limit is not None and row_limit >= full_n:
        row_limit = None
    if not rows:
        raise ValueError(f"{dataset_id}/{split} is empty")
    if prompt is not None:
        rows = [{**row, "messages": render(prompt, row)} for row in rows]
    tool_mode = "native" if model.get("tool_calling") == "native" else "prompt"
    if task == "toolcall":
        rows = [{**row, "tool_mode": tool_mode} if row.get("tools") else row for row in rows]
    slice_by = str(library.get("slice_by") or "")
    digest = data_report["hashes"].get(split)
    if not digest:
        raise ValueError(f"{dataset_id}/{split} has no file hash")
    gpu_start = gpu_snapshot()
    started_at = datetime.now(UTC).isoformat()
    served = served_model or str(model.get("served_name") or model_id)
    judge_base_url, judge_token = base_url, token
    if runner == "endpoint" and str(model.get("engine")) in ENDPOINT_ENGINES:
        # Ollama / OpenAI-compatible: the card says where to go; nothing to swap.
        endpoint = resolve_endpoint(model, default_base_url=base_url, default_token=token)
        base_url, token = endpoint.base_url, endpoint.token
        served = served_model or endpoint.model
    if runner == "endpoint" and predictor is None:
        _assert_served(base_url, token, served)
    judge_name: str | None = None
    deferred = False
    if judge_mode(library) and defer_judge:
        if not judge_model:
            raise ValueError("a deferred judge pass needs judge_model")
        judge_name, deferred = judge_model, True
    elif judge_mode(library):
        judge_name = judge_model or (served if runner == "endpoint" else _serving_name(lab))
        if not judge_name:
            raise ValueError(
                "the judge library needs a served judge model: use the endpoint runner, "
                "pass judge_model, or start a model on the loopback endpoint"
            )
        if judge_model:
            judge_ep = resolve_by_name(
                judge_model,
                list_models(lab_root=lab),
                default_base_url=judge_base_url,
                default_token=judge_token,
            )
            judge_name, judge_base_url, judge_token = judge_ep.model, judge_ep.base_url, judge_ep.token
        else:
            judge_base_url, judge_token = base_url, token
        _assert_served(judge_base_url, judge_token, judge_name)
    call = predictor or predict
    # Constant baselines are one train-set statistic. Computing them per row
    # re-reads the train file once for every gold row.
    frozen_baseline: str | None = None
    if call is predict and runner == "baseline":
        if task in {"categorize", "route"}:
            frozen_baseline = _majority_reference(dataset_id, lab)
        elif task == "probability":
            frozen_baseline = _mean_probability(dataset_id, lab)
        elif task == "extract":
            frozen_baseline = ""
        elif task == "instruct":
            frozen_baseline = "ok"
        elif task == "toolcall":
            frozen_baseline = '{"name":"noop","arguments":{}}'
    total = len(rows)
    progress_payload = {
        "active": True,
        "done": 0,
        "total": total,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "split": split,
        "runner": runner,
        "row_limit": row_limit,
        "mode": "endpoint" if runner == "endpoint" else runner,
        "task": task,
        "library_id": library["id"],
        "settings_label": settings_label(
            settings["generation"],
            reasoning=bool(model.get("reasoning")),
            system_prompt=system_prompt,
            prompt_id=prompt_id,
        ),
        "concurrency": int(settings["generation"].get("concurrency") or 1),
        "has_system_prompt": bool((system_prompt or "").strip()),
    }
    progress(progress_payload)

    def _on_decision_row(done: int, _total: int) -> None:
        progress({**progress_payload, "done": done, "total": _total})

    reasoning = bool(model.get("reasoning"))
    effective_generation = settings["generation"]
    concurrency = int(effective_generation.get("concurrency") or 1)
    sent_generation = model_params(effective_generation)
    parallel = runner == "endpoint" and task != "decide" and concurrency > 1
    case_rows: list[dict[str, Any]] = []
    endpoint_client: httpx.Client | None = None
    jev_client: httpx.Client | None = None
    if runner == "endpoint" and predictor is None:
        endpoint_client = _endpoint_client(concurrency)
    extra_http: dict[str, Any] = {}
    if endpoint_client is not None:
        extra_http["client"] = endpoint_client
    predict_kwargs: dict[str, Any] = {
        "dataset_id": dataset_id,
        "model": served,
        "root": lab,
        "base_url": base_url,
        "token": token,
        "max_tokens": 1024 if reasoning else 128,
        "strip_reasoning": reasoning,
        "generation": sent_generation,
        "system_prompt": system_prompt,
        **extra_http,
    }

    def predict_row(row: dict[str, Any]) -> tuple[str, float, int | None, int | None, str | None]:
        if call is _BUILTIN_PREDICT and runner == "endpoint":
            kwargs = {k: v for k, v in predict_kwargs.items() if k not in {"dataset_id", "root"}}
            out = endpoint_completion(row, **kwargs)
            raw = out["raw"] if out["raw"].strip() and out["raw"].strip() != out["text"] else None
            return out["text"], out["latency_ms"], out["completion_tokens"], out["prompt_tokens"], raw
        return (*_unpack_prediction(call(runner, row, **predict_kwargs)), None)

    def case_prompt_text(row: dict[str, Any]) -> str:
        return case_prompt(row) if prompt is None else str(row["messages"][-1]["content"])

    tracker = LiveTracker(concurrency=concurrency if parallel else 1)
    sampler = PowerSampler()
    last_emit = [0.0]

    def emit(done: int) -> None:
        # Writing every row is wasted I/O at hundreds of rows per second; the final row always goes out.
        now = time.monotonic()
        if done < total and now - last_emit[0] < _LIVE_INTERVAL_S:
            return
        last_emit[0] = now
        progress({**progress_payload, "done": done, "live": tracker.snapshot(sampler)})

    def predict_tracked(row: dict[str, Any]) -> tuple[str, float, int | None, int | None, str | None]:
        result = predict_row(row)
        tracker.add(
            {
                "id": row.get("id"),
                "prompt": case_prompt_text(row),
                "reference": row.get("reference"),
                "prediction": result[0],
                "latency_ms": result[1],
                "completion_tokens": result[2],
                "prompt_tokens": result[3],
                **score_case(task, result[0], row),
            }
        )
        return result

    example = (
        request_example(
            build_chat_request(
                rows[0],
                model=served,
                max_tokens=predict_kwargs["max_tokens"],
                generation=sent_generation,
                system_prompt=system_prompt,
            )
        )
        if runner == "endpoint" and task != "decide"
        else None
    )
    scoring_wall_s: float | None = None
    try:
        with sampler:
            scoring_started = time.perf_counter()
            decide_policy: ChatPolicy | ChoicePolicy | None = None
            if task == "decide" and runner == "decision" and decider is None:
                if not model.get("installed"):
                    raise ValueError(f"{model['id']} weights are not installed")
                play_engine = str(model.get("engine") or "")
                if play_engine == "jev":
                    if not token:
                        raise ValueError("DGX_LAB_API_TOKEN is not set")
                    jev_client = httpx.Client(timeout=120.0, limits=_HTTP_LIMITS)
                    agent: Any = JevClient(
                        str(model["local_dir"]),
                        base_url=base_url,
                        token=token,
                        served_name=served,
                        client=jev_client,
                    )
                else:
                    agent = _cached_laya(str(model["local_dir"]), str(model.get("subfolder") or ""))
                decide_policy = ChoicePolicy(agent)
            elif task == "decide" and runner == "endpoint":
                decide_policy = ChatPolicy(
                    _chat_complete(
                        dataset_id=dataset_id,
                        served=served,
                        lab=lab,
                        base_url=base_url,
                        token=token,
                        decode=campaign_decode(model),
                        call=call,
                        extra_http=extra_http,
                    )
                )
            decision_rows = (
                _score_decision(
                    model,
                    rows,
                    task=task,
                    dataset_id=dataset_id,
                    lab=lab,
                    decider=decider,
                    base_url=base_url,
                    token=token,
                    decision_adapter=(
                        "reference-choice"
                        if decision_adapter == "reference-choice"
                        or (
                            decision_adapter == "auto"
                            and task not in {"categorize", "route", "probability", "decide"}
                        )
                        else "none"
                    ),
                    on_row=_on_decision_row,
                )
                if runner == "decision" and task != "decide"
                else None
            )
            prefetched = (
                _predict_parallel(rows, predict_tracked, workers=concurrency, lab=lab, on_done=emit)
                if parallel
                else None
            )
            for index, row in enumerate(rows):
                _raise_if_stopped(lab)
                raw_text: str | None = None
                if decision_rows is not None:
                    text, latency_ms, completion_tokens, prompt_tokens = decision_rows[index]
                    scored = score_case(task, text, row)
                elif task == "decide":
                    played = play_episode(
                        row,
                        runner=runner,
                        act=None if decide_policy is None else decide_policy.act,
                    )
                    text = str(played["prediction"])
                    latency_ms = float(played["latency_ms"])
                    completion_tokens = played["completion_tokens"]
                    prompt_tokens = played["prompt_tokens"]
                    scored = {
                        key: played[key]
                        for key in (
                            "ok",
                            "exact",
                            "f1",
                            "format_ok",
                            "episode_return",
                            "invalid_actions",
                            "steps",
                            "transcript",
                            "crashed",
                            "score",
                            "levels_cleared",
                            "survival_steps",
                            "decision_latencies",
                        )
                    }
                elif frozen_baseline is not None:
                    text, latency_ms, completion_tokens, prompt_tokens = frozen_baseline, 0.0, None, None
                    scored = score_case(task, text, row)
                else:
                    predicted = prefetched[index] if prefetched is not None else predict_row(row)
                    text, latency_ms, completion_tokens, prompt_tokens, raw_text = predicted
                    scored = score_case(task, text, row)
                case = {
                    "id": row.get("id"),
                    "prompt": case_prompt_text(row),
                    "reference": row.get("reference"),
                    "prediction": text,
                    "latency_ms": round(latency_ms, 3),
                    **scored,
                }
                if completion_tokens is not None:
                    case["completion_tokens"] = completion_tokens
                if prompt_tokens is not None:
                    case["prompt_tokens"] = prompt_tokens
                if raw_text is not None:
                    case["raw_prediction"] = raw_text
                if slice_by:
                    case["slice"] = str((row.get("fields") or {}).get(slice_by) or "unlabelled")
                if row.get("tools"):
                    case["tool_mode"] = row.get("tool_mode") or "prompt"
                case_rows.append(case)
                if prefetched is None:
                    tracker.add(case)
                    emit(index + 1)
            scoring_wall_s = time.perf_counter() - scoring_started
        if judge_name is not None and not deferred:
            judge_payload = {
                **progress_payload,
                "phase": "judging",
                "done": 0,
                "live": tracker.snapshot(sampler),
            }
            progress(judge_payload)

            def _on_judge(index: int, _case: dict[str, Any]) -> None:
                _raise_if_stopped(lab)
                progress({**judge_payload, "done": index + 1})

            case_rows = _judge_pass(
                case_rows,
                rows=rows,
                task=task,
                library=library,
                judge_model=judge_name,
                base_url=judge_base_url,
                token=judge_token,
                on_row=_on_judge,
            )
    finally:
        if endpoint_client is not None:
            endpoint_client.close()
        if jev_client is not None:
            jev_client.close()
        clear_progress(lab)
    alignment = str(model.get("alignment") or "")
    engine = str(model.get("engine") or "")
    tokens_out = sum(int(case.get("completion_tokens") or 0) for case in case_rows)
    energy = sampler.summary(tokens_out)
    sha = prompt_sha(prompt) if prompt is not None else None
    run_config = config_sha(
        generation=effective_generation,
        system_prompt=system_prompt,
        judge_model=judge_name,
        decision_adapter=decision_adapter,
    )
    metrics = aggregate_metrics(case_rows, library, pending=deferred)
    metrics.update(
        {
            "model_id": model_id,
            "alignment": alignment,
            "engine": engine,
            "dataset_id": dataset_id,
            "task": task,
            "split": split,
            "runner": runner,
            "dataset_sha256": digest,
            "row_limit": row_limit,
            "decision_adapter": decision_adapter_used,
            **{key: energy[key] for key in ENERGY_KEYS},
        }
    )
    kpi = _library_kpis(metrics, library, pending=deferred)
    metrics["kpi"] = kpi

    config_dir = lab / "pipeline"
    config_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{prompt_id}" if prompt_id else ""
    config_path = config_dir / f"{dataset_id}-{model_id}-{runner}-{split}{suffix}.yaml"
    import yaml

    frozen_config = {
        "name": f"{dataset_id}-{model_id}-{runner}",
        "model": {"served_name": served, "alignment": alignment, "engine": engine},
        "dataset": {"id": dataset_id, "task": task, "sha256": digest},
        "library_id": library["id"],
        "scorer_id": library["scorer_id"],
        "split": split,
        "runner": runner,
        "row_limit": row_limit if row_limit is not None else "all",
        "decision_adapter": decision_adapter_used,
        "eval": {"suite": task},
        "generation": {**recorded_generation(effective_generation), "system_prompt": system_prompt or ""},
        "prompt_id": prompt_id,
        "prompt_sha": sha,
        "config_sha": run_config,
        **({"judge_model": judge_name} if judge_name else {}),
    }
    config_path.write_text(yaml.safe_dump(frozen_config, sort_keys=False), encoding="utf-8")
    run_id, dest = create_run(
        config_path,
        root=lab,
        extra_meta={
            "via": "pipeline",
            "model_id": model_id,
            "alignment": alignment,
            "engine": engine,
            "dataset_id": dataset_id,
            "split": split,
            "runner": runner,
            "task": task,
            "library_id": library["id"],
            "scorer_id": library["scorer_id"],
            "dataset_sha256": digest,
            "row_limit": row_limit,
            "generation": {**recorded_generation(effective_generation), "system_prompt": system_prompt or ""},
            "settings_label": settings_label(
                effective_generation, reasoning=reasoning, system_prompt=system_prompt, prompt_id=prompt_id
            ),
            "prompt_id": prompt_id,
            "prompt_sha": sha,
            "config_sha": run_config,
            "decision_adapter_mode": decision_adapter,
            **_provenance(model_id, lab),
            "energy_j": energy["energy_j"],
            "j_per_1k_tokens": energy["j_per_1k_tokens"],
            "peak_mem_gb": energy["peak_mem_gb"],
            **(judge_provenance(library, task, judge_name) if judge_name else {}),
        },
    )
    status = AWAITING_JUDGE if deferred else "passed" if kpi["ok"] else "failed_kpi"
    update_run_status(run_id, status, root=lab, metrics=metrics)
    write_json(dest / "cases.json", case_rows)
    insights = run_insights(case_rows, task=task, library=library, metrics=metrics)
    tele = insights["telemetry"]
    write_json(
        dest / "profile.json",
        {
            "started_at": started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "runner": runner,
            "n": len(case_rows),
            "gpu_start": gpu_start,
            "gpu_end": gpu_snapshot(),
            "mean_latency_ms": tele.get("mean"),
            "p50_latency_ms": tele.get("p50"),
            "p95_latency_ms": tele.get("p95"),
            "p99_latency_ms": tele.get("p99"),
            "max_latency_ms": tele.get("max"),
            "tokens_per_second": tele.get("tokens_per_second"),
            "concurrency": concurrency if runner == "endpoint" else None,
            "scoring_wall_s": None if scoring_wall_s is None else round(scoring_wall_s, 3),
            "rows_per_s": round(len(case_rows) / scoring_wall_s, 3) if scoring_wall_s else None,
            "request_example": example,
            "power_timeline": sampler.timeline(),
            **energy,
        },
    )
    public = {key: value for key, value in metrics.items() if key != "cases"}
    return {"run_id": run_id, "status": status, "metrics": public, "kpi": kpi}


def _judge_pass(
    cases: list[dict[str, Any]],
    *,
    rows: list[dict[str, Any]],
    task: str,
    library: dict[str, Any],
    judge_model: str,
    base_url: str,
    token: str,
    on_row: Callable[[int, dict[str, Any]], None],
) -> list[dict[str, Any]]:
    """The library's judge pass. The by-task score rubric keeps the original one-request-at-a-time path."""
    if judge_mode(library) == "score" and not library.get("judge_rubric"):
        return judge_cases(
            cases, task=task, judge_model=judge_model, base_url=base_url, token=token, on_row=on_row
        )
    return apply_judge(
        cases,
        task=task,
        library=library,
        rows_by_id={str(row.get("id")): row for row in rows},
        judge_model=judge_model,
        base_url=base_url,
        token=token,
        on_row=on_row,
    )


def _library_kpis(
    metrics: dict[str, Any], library: dict[str, Any], *, pending: bool = False
) -> dict[str, Any]:
    """The library's KPI gates. A run still waiting for its judge has no verdict yet, not a failing one."""
    if pending:
        return {"ok": None, "pending": True, "gates": []}
    kpi_path = repo_root() / "configs" / "kpis" / "tasks.yaml"
    return evaluate_kpis(metrics, _gates_for_library(load_kpi_config(kpi_path), library)).to_dict()


# Run facts that live in metrics.json beside the scores; a re-judge keeps them as they were.
_RUN_FACTS = (
    "model_id",
    "alignment",
    "engine",
    "dataset_id",
    "task",
    "split",
    "runner",
    "dataset_sha256",
    "row_limit",
    "decision_adapter",
    *ENERGY_KEYS,
)


def rejudge_run(
    run_id: str,
    *,
    judge_model: str,
    root: Path | None = None,
    base_url: str = MODEL_BASE_URL,
    token: str = "",
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run (or rerun) the judge pass of a saved run with the served ``judge_model``; rewrite its scores and gates.

    Predictions are never regenerated: the judge reads ``cases.json``, so a different judge or rubric can be
    compared on exactly the same answers.
    """
    lab = ensure_data_layout(root or data_root())
    record = load_run(run_id, lab)
    meta, dest = record["meta"], record["path"]
    library = get_library(str(meta.get("library_id") or ""))
    if not judge_mode(library):
        raise ValueError(f"run {run_id} uses {library['id']}, which has no judge pass")
    cases = load_cases(dest)
    if not cases:
        raise ValueError(f"run {run_id} has no saved cases to judge")
    task = str(meta.get("task") or "")
    with pipeline_lock(
        lab,
        note={
            "model_id": judge_model,
            "dataset_id": meta.get("dataset_id"),
            "split": meta.get("split"),
            "runner": "judge",
            "row_limit": None,
        },
    ):
        token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
        judge_ep = resolve_by_name(
            judge_model, list_models(lab_root=lab), default_base_url=base_url, default_token=token
        )
        judge_model, base_url, token = judge_ep.model, judge_ep.base_url, judge_ep.token
        _cancel_path(lab).unlink(missing_ok=True)
        _assert_served(base_url, token, judge_model)
        rows = load_split(str(meta["dataset_id"]), str(meta["split"]), lab)
        base = {
            "active": True,
            "phase": "judging",
            "done": 0,
            "total": len(cases),
            "model_id": meta.get("model_id"),
            "dataset_id": meta.get("dataset_id"),
            "split": meta.get("split"),
            "runner": "judge",
            "task": task,
            "library_id": library["id"],
            "judge_model": judge_model,
        }
        write_progress(lab, base)

        def on_row(index: int, _case: dict[str, Any]) -> None:
            _raise_if_stopped(lab)
            write_progress(lab, {**base, "done": index + 1})
            if on_progress is not None:
                on_progress(index + 1, len(cases), "judging")

        try:
            judged = _judge_pass(
                cases,
                rows=rows,
                task=task,
                library=library,
                judge_model=judge_model,
                base_url=base_url,
                token=token,
                on_row=on_row,
            )
        finally:
            clear_progress(lab)
    previous = read_json(dest / "metrics.json") if (dest / "metrics.json").exists() else {}
    metrics = aggregate_metrics(judged, library)
    metrics.update({key: previous.get(key) for key in _RUN_FACTS if key in previous})
    kpi = _library_kpis(metrics, library)
    metrics["kpi"] = kpi
    status = "passed" if kpi["ok"] else "failed_kpi"
    meta = read_json(dest / "meta.json")
    generation = dict(meta.get("generation") or {})
    system_prompt = generation.pop("system_prompt", "") or None
    meta.update(judge_provenance(library, task, judge_model))
    meta["judged_at"] = datetime.now(UTC).isoformat()
    meta["config_sha"] = config_sha(
        generation=generation,
        system_prompt=system_prompt,
        judge_model=judge_model,
        decision_adapter=str(meta.get("decision_adapter_mode") or "auto"),
    )
    write_json(dest / "meta.json", meta)
    write_json(dest / "cases.json", judged)
    update_run_status(run_id, status, root=lab, metrics=metrics)
    public = {key: value for key, value in metrics.items() if key != "cases"}
    return {"run_id": run_id, "status": status, "metrics": public, "kpi": kpi}
