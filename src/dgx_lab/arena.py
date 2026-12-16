# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""The Snake arena: who can play, editable rules, play settings, streamed matches and series, the log, the leaderboard."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import statistics
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from queue import Queue
from typing import Any

import httpx
import yaml

from dgx_lab.audit import audit
from dgx_lab.catalog import _yaml_for_id, list_models, model_by_id, models_config_dir
from dgx_lab.endpoints import ENDPOINT_ENGINES
from dgx_lab.endpoints import readiness as endpoint_readiness
from dgx_lab.endpoints import resolve as resolve_endpoint
from dgx_lab.games.match import SCHEMA, new_snake_world, run_match
from dgx_lab.games.observe import (
    RULES_MAX_CHARS,
    default_snake_rules,
    rules_path,
    rules_sha,
    saved_rules,
    snake_observation,
    snake_rules,
    snake_screen,
)
from dgx_lab.games.sim import FOODS_PER_LEVEL, initial_state, snapshot
from dgx_lab.gpu_coordination import laya_match_lease
from dgx_lab.jev import jev_head_ready
from dgx_lab.paths import data_root, ensure_data_layout, load_yaml
from dgx_lab.pipeline import (
    _HTTP_LIMITS,
    _assert_served,
    _cached_laya,
    _jev_is_served,
    _served_ids,
    laya_runtime_status,
    model_readiness,
    resolve_runner,
)
from dgx_lab.players.base import MatchView, Player, model_observation
from dgx_lab.players.chat import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, chat_messages, play_decode
from dgx_lab.players.choice import choice_questions
from dgx_lab.players.control import control_cards, is_control
from dgx_lab.players.registry import build_player, play_interface
from dgx_lab.ports import MODEL_BASE_URL

DEFAULT_BASE_URL = MODEL_BASE_URL
OBSERVATION_FORMATS = ("structured", "screen")
PLAY_KEYS = ("thinking", "temperature", "max_tokens", "observation_format")
SERIES_MAX = 20
CONTROL_NOTE = (
    "Scripted Snake control. It reads the board directly and does not use a model prompt or the rules."
)


def list_arena_models(
    *,
    root: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    token: str = "",
) -> dict[str, Any]:
    """Models that can play right now (served endpoint or installed decision head), then the scripted controls."""
    lab = ensure_data_layout(root or data_root())
    token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
    ready = model_readiness(root=lab, base_url=base_url, token=token)
    catalog = {item["id"]: item for item in list_models(lab_root=lab)}
    models: list[dict[str, Any]] = []
    for row in ready["models"]:
        if row.get("expected_runner") not in {"endpoint", "decision"}:
            continue
        card = catalog.get(row["model_id"])
        if not card:
            continue
        serving = bool(row.get("serving"))
        blocker = row.get("blocker")
        gpu_blocker = _laya_gpu_blocker(lab) if str(card.get("engine") or "") == "laya" else None
        if str(card.get("engine") or "") == "jev" and serving:
            if not token:
                serving = False
                blocker = "DGX_LAB_API_TOKEN is not set"
            else:
                try:
                    served = _served_ids(base_url, token)
                    if not _jev_is_served(card, served):
                        serving = False
                        blocker = f"{card.get('served_name') or 'jev-decision'} is not being served"
                except ValueError as exc:
                    serving = False
                    blocker = str(exc)
        models.append(
            {
                "id": card["id"],
                "name": card["name"],
                "alignment": card.get("alignment") or "",
                "engine": card["engine"],
                "served_name": row["served_name"],
                "serving": serving,
                "readiness_reason": blocker,
                "gpu_blocker": gpu_blocker,
                "runtime": laya_runtime_status(
                    str(card.get("local_dir") or ""), str(card.get("subfolder") or "")
                )
                if str(card.get("engine") or "") == "laya"
                else None,
                "expected_runner": row["expected_runner"],
                "interface": play_interface(card),
            }
        )
    return {"token_set": ready["token_set"], "models": models + control_cards()}


def require_arena_model(
    model_id: str,
    *,
    root: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    token: str = "",
) -> dict[str, Any]:
    """A control, a served endpoint, or an available decision model. Oracle and baseline runners do not play here."""
    if is_control(model_id):
        for card in control_cards():
            if card["id"] == model_id:
                return card
        raise ValueError(f"Unknown control: {model_id}")
    lab = ensure_data_layout(root or data_root())
    model = model_by_id(model_id, lab_root=lab)
    resolved = resolve_runner(model, None)
    if resolved not in {"endpoint", "decision"}:
        raise ValueError(f"{model_id} does not play")
    engine = str(model.get("engine") or "")
    token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
    if resolved == "endpoint" and engine in ENDPOINT_ENGINES:
        _ready, blocker = endpoint_readiness(model)
        if blocker:
            raise ValueError(blocker)
    elif resolved == "endpoint":
        _assert_served(base_url, token, str(model.get("served_name") or model_id))
    elif engine == "jev":
        if not model.get("installed"):
            raise ValueError(f"{model_id} weights are not installed")
        if not jev_head_ready(str(model.get("local_dir") or "")):
            raise ValueError(f"{model_id} decision head is missing")
        if not token:
            raise ValueError("DGX_LAB_API_TOKEN is not set")
        if not _jev_is_served(model, _served_ids(base_url, token)):
            raise ValueError(f"{model.get('served_name') or 'jev-decision'} is not being served")
    elif engine == "laya":
        blocker = _laya_gpu_blocker(lab)
        if blocker:
            raise ValueError(blocker)
        if not model.get("installed"):
            raise ValueError(f"{model_id} weights are not installed")
        if importlib.util.find_spec("laya") is None:
            raise ValueError("laya is not installed. Run uv sync --extra decision")
    else:
        raise ValueError(f"{model_id} does not play")
    return model


def _laya_gpu_blocker(lab: Path) -> str | None:
    """Why an in-process Laya model must wait before using the shared GPU."""
    from dgx_lab.jobs import active_job
    from dgx_lab.model_server import read_serving, serving_busy
    from dgx_lab.training.store import TRAIN_RESOURCE, training_busy

    busy = serving_busy()
    if busy:
        return f"{busy}; stop it or wait before playing a Laya model"
    serving = read_serving(lab).get("model_id")
    if serving:
        return f"{serving} is using the GPU; stop it on Models before playing a Laya model"
    training = training_busy(lab)
    if training:
        return f"{training}; wait before playing a Laya model"
    training_job = active_job(TRAIN_RESOURCE)
    if training_job:
        return "A training run is starting or using the GPU; wait before playing a Laya model"
    if active_job("pipeline"):
        return "A model score is starting or using the GPU; wait before playing a Laya model"
    from dgx_lab.pipeline import pipeline_progress

    progress = pipeline_progress(lab)
    if progress.get("active"):
        return "A model score is using the GPU; wait before playing a Laya model"
    return None


def _card(model_id: str, lab: Path, config_root: Path | None = None) -> dict[str, Any]:
    if is_control(model_id):
        card = next((item for item in control_cards() if item["id"] == model_id), None)
        if card is None:
            raise ValueError(f"Unknown control: {model_id}")
        return card
    return model_by_id(model_id, lab_root=lab, config_root=config_root)


def _observation_format(card: dict[str, Any]) -> str:
    if str(card.get("engine") or "") == "control":
        return "screen"
    play = card.get("play") if isinstance(card.get("play"), dict) else {}
    return str(play.get("observation_format") or "structured")


def arena_brief(*, model_id: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """What the selected adapter is told, next to a sample screen. The match itself draws a fresh board."""
    lab = ensure_data_layout(root or data_root())
    state = initial_state(new_snake_world(random.Random()))
    view = MatchView(
        state=state,
        rules=snake_rules(root=lab),
        screen=snake_screen(state, []),
        observation=snake_observation(state),
    )
    interface = "chat"
    observation_format = "structured"
    standing = chat_messages(view)[0]["content"]
    if model_id:
        card = _card(model_id, lab)
        interface = play_interface(card)
        observation_format = _observation_format(card)
        if interface == "choice":
            standing = choice_questions(view, observation_format)["lab"]["instructions"]
        elif interface == "chat":
            standing = chat_messages(view, observation_format)[0]["content"]
        elif interface == "control":
            standing = CONTROL_NOTE
    return {
        "game": "snake",
        "interface": interface,
        "rules": standing,
        "board": view.screen,
        "observation": model_observation(view, observation_format),
        "state": snapshot(state),
    }


# --- Editable rules -----------------------------------------------------------------------------


def _read_rules_file(lab: Path) -> dict[str, Any]:
    try:
        data = json.loads(rules_path(lab).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def arena_rules(*, model_id: str | None = None, root: Path | None = None) -> dict[str, Any]:
    """The rules text the selected model receives (edited or default) and the default it replaces."""
    lab = ensure_data_layout(root or data_root())
    observation_format = "structured"
    interface = "chat"
    if model_id:
        card = _card(model_id, lab)
        observation_format = _observation_format(card)
        interface = play_interface(card)
    saved = saved_rules(lab)
    default = default_snake_rules(observation_format)
    text = saved or default
    return {
        "game": "snake",
        "rules": text,
        "default": default,
        "edited": saved is not None,
        "sha": rules_sha(text),
        "max_chars": RULES_MAX_CHARS,
        "interface": interface,
        "updated_at": _read_rules_file(lab).get("updated_at") if saved else None,
    }


def save_arena_rules(text: Any, *, root: Path | None = None) -> dict[str, Any]:
    """Every chat and choice model gets this text from its next match on. Scripted controls ignore it."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("rules cannot be empty")
    clean = text.strip()
    if len(clean) > RULES_MAX_CHARS:
        raise ValueError(f"rules are {len(clean)} characters; the limit is {RULES_MAX_CHARS}")
    lab = ensure_data_layout(root or data_root())
    path = rules_path(lab)
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = rules_sha(clean)
    record = {
        "game": "snake",
        "rules": clean,
        "sha": sha,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    audit("arena.rules", lab_root=lab, sha=sha, chars=len(clean))
    return arena_rules(root=lab)


def reset_arena_rules(*, root: Path | None = None) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    path = rules_path(lab)
    if path.exists():
        path.unlink()
        audit("arena.rules", lab_root=lab, reset=True)
    return arena_rules(root=lab)


# --- Per-model play settings --------------------------------------------------------------------


def settings_label(settings: dict[str, Any]) -> str:
    """`thinking off · temp 0 · 16 tokens` for chat, the input view for choice, `scripted` for controls."""
    interface = settings.get("interface")
    if interface == "control":
        return "scripted"
    view = "screen view" if settings.get("observation_format") == "screen" else "structured view"
    if interface == "choice":
        return view
    thinking = settings.get("thinking")
    parts = [
        "thinking default" if thinking is None else f"thinking {'on' if thinking else 'off'}",
        f"temp {float(settings.get('temperature') or 0):g}",
        f"{int(settings.get('max_tokens') or DEFAULT_MAX_TOKENS)} tokens",
    ]
    if settings.get("observation_format") == "screen":
        parts.append(view)
    return " · ".join(parts)


def match_settings(card: dict[str, Any]) -> dict[str, Any]:
    """How this model is decoded in the arena: the card's `play:` block with the code defaults filled in."""
    interface = play_interface(card)
    if interface == "control":
        return {"interface": "control"}
    out: dict[str, Any] = {"interface": interface, "observation_format": _observation_format(card)}
    if interface == "chat":
        decode = play_decode(card)
        out.update(
            thinking=decode["thinking"], temperature=decode["temperature"], max_tokens=decode["max_tokens"]
        )
    return out


def play_settings(
    model_id: str, *, root: Path | None = None, config_root: Path | None = None
) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    card = _card(model_id, lab, config_root)
    settings = match_settings(card)
    interface = settings.pop("interface")
    fields = {"chat": list(PLAY_KEYS), "choice": ["observation_format"]}
    return {
        "model_id": model_id,
        "interface": interface,
        "play": settings,
        "fields": fields.get(interface, []),
        "observation_formats": list(OBSERVATION_FORMATS),
        "defaults": {
            "temperature": DEFAULT_TEMPERATURE,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "observation_format": "structured",
        },
        "settings_label": settings_label({"interface": interface, **settings}),
    }


def _clean_play(body: dict[str, Any], interface: str) -> dict[str, Any]:
    allowed = {"chat": set(PLAY_KEYS), "choice": {"observation_format"}}.get(interface, set())
    out: dict[str, Any] = {}
    for key, value in body.items():
        if key not in PLAY_KEYS:
            raise ValueError(f"unknown play setting: {key}")
        if key not in allowed:
            if value is None:
                continue
            raise ValueError(f"{key} does not apply to {interface} models")
        if value is None:
            out[key] = None
        elif key == "thinking":
            if not isinstance(value, bool):
                raise ValueError("thinking must be true or false")
            out[key] = value
        elif key == "temperature":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 2:
                raise ValueError("temperature must be between 0 and 2")
            out[key] = float(value)
        elif key == "max_tokens":
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 2048:
                raise ValueError("max tokens must be a whole number from 1 to 2048")
            out[key] = value
        elif value not in OBSERVATION_FORMATS:
            raise ValueError(f"observation format must be one of: {', '.join(OBSERVATION_FORMATS)}")
        else:
            out[key] = value
    return out


def update_play_settings(
    model_id: str,
    body: dict[str, Any],
    *,
    root: Path | None = None,
    config_root: Path | None = None,
) -> dict[str, Any]:
    """Write the card's `play:` block. A null value removes the key so the code default applies."""
    if is_control(model_id):
        raise ValueError("scripted controls have no play settings")
    if not isinstance(body, dict):
        raise ValueError("play settings must be an object")
    lab = ensure_data_layout(root or data_root())
    card = model_by_id(model_id, lab_root=lab, config_root=config_root)
    clean = _clean_play(body, play_interface(card))
    path = _yaml_for_id(models_config_dir(config_root), model_id)
    raw = load_yaml(path)
    before = dict(raw["play"]) if isinstance(raw.get("play"), dict) else {}
    play = dict(before)
    for key, value in clean.items():
        if value is None:
            play.pop(key, None)
        else:
            play[key] = value
    if play:
        raw["play"] = play
    else:
        raw.pop("play", None)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, path)
    audit("arena.play", lab_root=lab, model_id=model_id, before=before, after=play)
    return play_settings(model_id, root=lab, config_root=config_root)


# --- Match log, history, leaderboard ------------------------------------------------------------


def _log_path(root: Path) -> Path:
    path = root / "logs" / "arena-sessions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _trace_path(root: Path, match_id: str) -> Path:
    folder = root / "logs" / "arena-matches"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{match_id}.json"


def append_arena_log(record: dict[str, Any], root: Path) -> None:
    with _log_path(root).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "logs" / "arena-sessions.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("schema") == SCHEMA:
            rows.append(row)
    return rows


def read_arena_logs(root: Path, *, limit: int = 30) -> list[dict[str, Any]]:
    return list(reversed(_read_rows(root)[-limit:]))


def list_matches(root: Path, *, limit: int = 100, model_id: str | None = None) -> list[dict[str, Any]]:
    """Newest first. Each row is the logged record; its trace is at /api/arenas/matches/{match_id}."""
    rows = [row for row in _read_rows(root) if not model_id or row.get("model_id") == model_id]
    limit = max(1, min(int(limit), 1000))
    return list(reversed(rows[-limit:]))


def read_match_trace(root: Path, match_id: str) -> dict[str, Any]:
    if not match_id or any(ch not in "0123456789abcdef" for ch in match_id):
        raise ValueError("invalid match id")
    path = _trace_path(root, match_id)
    if not path.exists():
        raise FileNotFoundError(f"Unknown match: {match_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def _invalid_moves(item: dict[str, Any]) -> int:
    return int(item.get("unparsable_moves") or 0) + int(item.get("reversal_attempts") or 0)


def arena_leaderboard(root: Path) -> dict[str, Any]:
    """One row per (model, rules variant) across schema-2 matches. Older logs are ignored.

    Scripted controls ignore the rules, so all their matches share one row.
    """
    groups: dict[tuple[str, str | None], list[dict[str, Any]]] = defaultdict(list)
    for row in _read_rows(root):
        sha = None if row.get("interface") == "control" else row.get("rules_sha")
        groups[(str(row["model_id"]), sha)].append(row)
    rows = []
    for (model_id, sha), items in groups.items():
        count = len(items)
        steps = sum(int(item.get("steps") or 0) for item in items)
        unparsable = sum(int(item.get("unparsable_moves") or 0) for item in items)
        invalid = sum(_invalid_moves(item) for item in items)
        scores = [int(item.get("score") or 0) for item in items]
        levels = [
            int(item.get("level") or (1 + int(item.get("score") or 0) // FOODS_PER_LEVEL)) for item in items
        ]
        legal_rates = [float(item.get("legal_action_rate") or 0.0) for item in items]
        latencies = [float(item.get("mean_decision_latency_ms") or 0.0) for item in items]
        rows.append(
            {
                "model_id": model_id,
                "interface": items[-1].get("interface"),
                "rules_sha": sha,
                "rules_edited": sha is not None and any(bool(item.get("rules_edited")) for item in items),
                "settings_labels": sorted(
                    {str(item["settings_label"]) for item in items if item.get("settings_label")}
                ),
                "matches": count,
                "best_score": max(scores),
                "mean_score": sum(scores) / count,
                "best_level": max(levels),
                "mean_level": sum(levels) / count,
                "mean_steps": steps / count,
                "mean_survival_steps": sum(int(i.get("survival_steps") or i.get("steps") or 0) for i in items)
                / count,
                "mean_legal_action_rate": (
                    sum(
                        rate * int(item.get("steps") or 0)
                        for rate, item in zip(legal_rates, items, strict=False)
                    )
                    / steps
                    if steps
                    else 0.0
                ),
                "unparsable_rate": (unparsable / steps) if steps else 0.0,
                "invalid_move_rate": (invalid / steps) if steps else 0.0,
                "mean_decision_latency_ms": sum(latencies) / count,
                "p50_decision_latency_ms": sum(float(i.get("p50_decision_latency_ms") or 0.0) for i in items)
                / count,
                "p95_decision_latency_ms": sum(float(i.get("p95_decision_latency_ms") or 0.0) for i in items)
                / count,
                "last_ts": max(str(item.get("ts") or "") for item in items),
            }
        )
    rows.sort(
        key=lambda item: (-item["mean_score"], -item["best_score"], item["model_id"], str(item["rules_sha"]))
    )
    return {"game": "snake", "rows": rows}


def series_summary(records: list[dict[str, Any]], *, seed: int | None = None) -> dict[str, Any]:
    """Aggregate of a series: scores, survival, decision latency, and the share of invalid moves."""
    scores = [int(item.get("score") or 0) for item in records]
    steps = sum(int(item.get("steps") or 0) for item in records)
    count = len(records)
    return {
        "matches": count,
        "seed": seed,
        "scores": scores,
        "seeds": [item.get("seed") for item in records],
        "match_ids": [item.get("match_id") for item in records],
        "mean_score": statistics.fmean(scores) if scores else 0.0,
        "best_score": max(scores) if scores else 0,
        "worst_score": min(scores) if scores else 0,
        "mean_survival_steps": (
            statistics.fmean(int(item.get("survival_steps") or item.get("steps") or 0) for item in records)
            if records
            else 0.0
        ),
        "mean_decision_latency_ms": (
            statistics.fmean(float(item.get("mean_decision_latency_ms") or 0.0) for item in records)
            if records
            else 0.0
        ),
        "invalid_move_rate": (sum(_invalid_moves(item) for item in records) / steps) if steps else 0.0,
        "best_level": max((int(item.get("level") or 1) for item in records), default=1),
    }


# --- Playing ------------------------------------------------------------------------------------


def play_match(
    *,
    model_id: str,
    root: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    token: str = "",
    seed: int | None = None,
    series_id: str | None = None,
    on_frame: Any = None,
    stop: Any = None,
) -> dict[str, Any]:
    """One Snake life played by the selected adapter, logged with a replay trace."""
    lab = ensure_data_layout(root or data_root())
    model = require_arena_model(model_id, root=lab, base_url=base_url, token=token)
    token = token or os.environ.get("DGX_LAB_API_TOKEN", "")
    seed = int(seed) if seed is not None else random.SystemRandom().randrange(2**31)
    settings = match_settings(model)
    engine = str(model.get("engine") or "")
    if engine in ENDPOINT_ENGINES:
        endpoint = resolve_endpoint(model, default_base_url=base_url, default_token=token)
        base_url, token = endpoint.base_url, endpoint.token
        model = {**model, "served_name": endpoint.model}
    lease = laya_match_lease() if engine == "laya" else nullcontext()
    with lease:
        if engine == "laya":
            blocker = _laya_gpu_blocker(lab)
            if blocker:
                raise ValueError(blocker)
        with httpx.Client(timeout=300.0, limits=_HTTP_LIMITS) as client:
            player: Player = build_player(
                model,
                base_url=base_url,
                token=token,
                client=client,
                load_laya=_cached_laya,
                seed=seed,
            )
            played = run_match(player, seed=seed, on_frame=on_frame, stop=stop, root=lab)
    summary = played["summary"]
    match_id = uuid.uuid4().hex[:12]
    interface = summary.get("interface") or settings.get("interface")
    agent = getattr(player, "_agent", None)
    device = getattr(agent, "device", None)
    if engine == "laya":
        inference_device = str(getattr(device, "type", device or "unknown"))
    elif interface == "control":
        inference_device = "scripted"
    else:
        inference_device = engine if engine in ENDPOINT_ENGINES else "vllm"
    fallback_count = int(getattr(agent, "cpu_fallback_count", 0) or 0)
    runtime_warning = None
    if engine == "laya" and inference_device == "cpu":
        runtime_warning = "Laya ran on CPU; moves are slower than CUDA inference."
    elif fallback_count:
        runtime_warning = str(
            getattr(agent, "last_fallback_reason", None) or "Laya fell back to CPU during inference."
        )
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "match_id": match_id,
        "model_id": model_id,
        **{key: value for key, value in summary.items() if key != "player"},
        "settings": {key: value for key, value in settings.items() if key != "interface"},
        "settings_label": settings_label({**settings, "interface": interface}),
        "inference_device": inference_device,
        "runtime_warning": runtime_warning,
    }
    if series_id:
        record["series_id"] = series_id
    if summary.get("end_reason") == "stopped":
        record["logged"] = (
            False  # a match the user stopped is not a result: no log line, no leaderboard entry
        )
        return record
    _trace_path(lab, match_id).write_text(
        json.dumps({"match": record, "frames": played["trace"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    append_arena_log(record, lab)
    return record


Emit = Callable[[dict[str, Any]], None]
Stop = Callable[[], bool]


def _stream(work: Callable[[Emit, Stop], None]) -> Any:
    """Run `work` on a thread and yield its events as JSON lines. Closing the stream stops the work."""
    queue: Queue[dict[str, Any] | None] = Queue()
    cancelled = threading.Event()

    def worker() -> None:
        try:
            work(queue.put, cancelled.is_set)
        except Exception as exc:
            queue.put({"type": "error", "detail": str(exc)})
        finally:
            queue.put(None)

    threading.Thread(target=worker, daemon=True).start()
    try:
        while True:
            item = queue.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
    finally:
        cancelled.set()


def iter_match_events(
    *,
    model_id: str,
    root: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    token: str = "",
    seed: int | None = None,
) -> Any:
    """`step` per frame, then `done` with the logged result (or `error`)."""

    def work(emit: Emit, stop: Stop) -> None:
        result = play_match(
            model_id=model_id,
            root=root,
            base_url=base_url,
            token=token,
            seed=seed,
            on_frame=lambda frame: emit({"type": "step", "step": frame}),
            stop=stop,
        )
        emit({"type": "done", "result": result})

    return _stream(work)


def iter_series_events(
    *,
    model_id: str,
    count: int,
    root: Path | None = None,
    base_url: str = DEFAULT_BASE_URL,
    token: str = "",
    seed: int | None = None,
) -> Any:
    """`match_start`, `step`, `match_done` per match (match i uses seed + i), then `series_done`."""
    if not 1 <= int(count) <= SERIES_MAX:
        raise ValueError(f"a series is 1 to {SERIES_MAX} matches")
    base = int(seed) if seed is not None else random.SystemRandom().randrange(2**31 - SERIES_MAX)
    series_id = uuid.uuid4().hex[:12]

    def work(emit: Emit, stop: Stop) -> None:
        records: list[dict[str, Any]] = []
        for index in range(int(count)):
            if stop():
                return
            match_seed = base + index
            emit(
                {
                    "type": "match_start",
                    "series_id": series_id,
                    "index": index,
                    "count": count,
                    "seed": match_seed,
                }
            )
            record = play_match(
                model_id=model_id,
                root=root,
                base_url=base_url,
                token=token,
                seed=match_seed,
                series_id=series_id,
                on_frame=lambda frame, i=index: emit({"type": "step", "index": i, "step": frame}),
                stop=stop,
            )
            records.append(record)
            emit({"type": "match_done", "index": index, "result": record})
        if stop():
            return
        emit(
            {
                "type": "series_done",
                "series_id": series_id,
                "model_id": model_id,
                "summary": series_summary(records, seed=base),
            }
        )

    return _stream(work)
