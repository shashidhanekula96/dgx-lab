# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Per-model run defaults and the one resolver every run, batch and playground call uses."""

from __future__ import annotations

from typing import Any

GENERATION_BOUNDS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "frequency_penalty": (-2.0, 2.0),
    "presence_penalty": (-2.0, 2.0),
}
GENERATION_KEYS = (*GENERATION_BOUNDS, "max_tokens", "thinking", "concurrency")
MAX_CONCURRENCY = 64
DEFAULT_CONCURRENCY = 1
DEFAULT_TEMPERATURE = 0
DEFAULT_MAX_TOKENS = 128
THINKING_MAX_TOKENS = 1024
# Open-ended answers, grounded answers and call lists do not fit the short-label default.
TASK_MAX_TOKENS = {"generate": 1024, "rag": 512, "toolcall": 512, "expert": 512}
SYSTEM_PROMPT_LIMIT = 8000
SETTINGS_ENGINES = {"vllm", "ollama", "openai"}  # chat engines; see dgx_lab.endpoints.CHAT_ENGINES
LABEL_SEPARATOR = " · "


def validate_generation(generation: dict[str, Any]) -> None:
    """Normalize sampling values in place. Raises ValueError on anything out of range."""
    for name, (minimum, maximum) in GENERATION_BOUNDS.items():
        value = generation.get(name)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number") from exc
        if not minimum <= numeric <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")
        generation[name] = numeric
    if generation.get("thinking") is not None and not isinstance(generation["thinking"], bool):
        raise ValueError("thinking must be true or false")
    if "max_tokens" in generation:
        generation["max_tokens"] = _positive_int(
            generation["max_tokens"], "max_tokens must be a positive integer"
        )
    if "concurrency" in generation:
        value = _positive_int(
            generation["concurrency"], f"concurrency must be between 1 and {MAX_CONCURRENCY}"
        )
        if value > MAX_CONCURRENCY:
            raise ValueError(f"concurrency must be between 1 and {MAX_CONCURRENCY}")
        generation["concurrency"] = value


def _positive_int(value: Any, message: str) -> int:
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if number < 1 or (isinstance(value, float) and value != number):
        raise ValueError(message)
    return number


def empty_defaults() -> dict[str, Any]:
    return {"system_prompt": "", "prompt_id": None, "generation": {}}


def validate_defaults(raw: Any, *, check_prompt: bool = True) -> dict[str, Any]:
    """A card's ``defaults:`` block, normalized. On save, ``prompt_id`` must name an existing template."""
    if raw is None:
        return empty_defaults()
    if not isinstance(raw, dict):
        raise ValueError("defaults must be a mapping")
    unknown = set(raw) - {"system_prompt", "prompt_id", "generation"}
    if unknown:
        raise ValueError(f"unknown defaults fields: {', '.join(sorted(unknown))}")
    system_prompt = raw.get("system_prompt") or ""
    if not isinstance(system_prompt, str):
        raise ValueError("system_prompt must be a string")
    if len(system_prompt) > SYSTEM_PROMPT_LIMIT or "\x00" in system_prompt:
        raise ValueError(f"system_prompt must be at most {SYSTEM_PROMPT_LIMIT} characters")
    prompt_id = raw.get("prompt_id") or None
    if prompt_id is not None:
        from dgx_lab.prompts import get_prompt

        if not isinstance(prompt_id, str):
            raise ValueError("prompt_id must be a string")
        if check_prompt:
            try:
                get_prompt(prompt_id)
            except FileNotFoundError as exc:
                raise ValueError(str(exc)) from exc
    if prompt_id and system_prompt.strip():
        raise ValueError("use prompt_id or system_prompt, not both")
    generation = raw.get("generation") or {}
    if not isinstance(generation, dict):
        raise ValueError("generation must be a mapping")
    bad = set(generation) - set(GENERATION_KEYS)
    if bad:
        raise ValueError(f"unknown generation fields: {', '.join(sorted(bad))}")
    generation = {key: value for key, value in generation.items() if value is not None}
    validate_generation(generation)
    return {"system_prompt": system_prompt, "prompt_id": prompt_id, "generation": generation}


def card_defaults(raw: Any) -> dict[str, Any]:
    """Lenient read for the catalog: no disk access, and a template deleted since the save does not wipe the
    rest of the block (a run that names it fails with "Unknown prompt template"). A malformed block reads as empty."""
    try:
        return validate_defaults(raw, check_prompt=False)
    except ValueError:
        return empty_defaults()


def _explicit(generation: dict[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (generation or {}).items() if value is not None}


def resolve_settings(
    model: dict[str, Any],
    *,
    generation: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    prompt_id: str | None = None,
    runner: str = "endpoint",
    task: str | None = None,
) -> dict[str, Any]:
    """Effective settings: the request wins, then the model's defaults, then the built-ins.

    Only endpoint runs take settings. A request that names a system prompt or a template owns the prompt
    slot, so the model's default prompt is not mixed in. A default template applies only to its own task.
    """
    if runner != "endpoint":
        return {"generation": {}, "system_prompt": system_prompt or "", "prompt_id": prompt_id or None}
    defaults = model.get("defaults") if isinstance(model.get("defaults"), dict) else empty_defaults()
    merged = {**_explicit(defaults.get("generation")), **_explicit(generation)}
    thinks = bool(model.get("reasoning")) and merged.get("thinking") is not False
    effective = {
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": max(
            THINKING_MAX_TOKENS if thinks else 0, TASK_MAX_TOKENS.get(task or "", DEFAULT_MAX_TOKENS)
        ),
        "concurrency": DEFAULT_CONCURRENCY,
        **merged,
    }
    if (system_prompt or "").strip() or prompt_id:
        return {"generation": effective, "system_prompt": system_prompt or "", "prompt_id": prompt_id or None}
    default_prompt = defaults.get("prompt_id") or None
    if default_prompt and task:
        from dgx_lab.prompts import get_prompt

        try:
            if get_prompt(default_prompt)["task"] != task:
                default_prompt = None
        except (FileNotFoundError, ValueError):
            default_prompt = None
    return {
        "generation": effective,
        "system_prompt": str(defaults.get("system_prompt") or ""),
        "prompt_id": default_prompt,
    }


def model_params(generation: dict[str, Any]) -> dict[str, Any]:
    """What reaches the model: concurrency is a lab setting, not a sampling parameter."""
    return {key: value for key, value in generation.items() if key != "concurrency"}


def recorded_generation(generation: dict[str, Any]) -> dict[str, Any]:
    """Generation as stored in meta and hashed. Concurrency 1 is left out so pre-concurrency runs still match."""
    if generation.get("concurrency", DEFAULT_CONCURRENCY) == DEFAULT_CONCURRENCY:
        return model_params(generation)
    return dict(generation)


def _num(value: Any) -> str:
    return f"{float(value):g}"


def settings_label(
    generation: dict[str, Any] | None,
    *,
    reasoning: bool = False,
    system_prompt: str | None = None,
    prompt_id: str | None = None,
) -> str:
    """One line such as ``thinking off · temp 0 · 128 tokens · concurrency 8``. Empty for runs that send no settings."""
    gen = {
        key: value
        for key, value in (generation or {}).items()
        if key != "system_prompt" and value is not None
    }
    parts: list[str] = []
    if gen:
        if "thinking" in gen:
            parts.append("thinking on" if gen["thinking"] else "thinking off")
        elif reasoning:
            parts.append("thinking on")
        if "temperature" in gen:
            parts.append(f"temp {_num(gen['temperature'])}")
        if "top_p" in gen:
            parts.append(f"top_p {_num(gen['top_p'])}")
        for key, short in (("frequency_penalty", "freq"), ("presence_penalty", "pres")):
            if key in gen:
                parts.append(f"{short} {_num(gen[key])}")
        if "max_tokens" in gen:
            parts.append(f"{int(gen['max_tokens'])} tokens")
        parts.append(f"concurrency {int(gen.get('concurrency') or DEFAULT_CONCURRENCY)}")
    if prompt_id:
        parts.append(f"prompt {prompt_id}")
    elif (system_prompt or "").strip():
        parts.append("system prompt")
    return LABEL_SEPARATOR.join(parts)
