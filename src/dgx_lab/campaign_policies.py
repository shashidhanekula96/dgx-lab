# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""One-word policies for the 2-goal / 2-pellet Pipeline campaign. The live Arena uses dgx_lab.players."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from dgx_lab.episodes import (
    ACTIONS,
    choice_facts,
    direction_labels,
    live_brief,
    live_system,
    play_rules,
)

CHOICE_LEAD = "Reply with exactly one label from"
LIVE_STOP = ["\n"]

CompleteFn = Callable[[str, str], tuple[str, float, int | None, int | None]]


def campaign_decode(model: dict[str, Any]) -> dict[str, Any]:
    """Decode knobs for one-word campaign play. YAML `campaign:` overrides."""
    overlay = model.get("campaign") if isinstance(model.get("campaign"), dict) else {}
    reasoning = bool(model.get("reasoning"))
    max_tokens = (
        int(overlay["max_tokens"]) if overlay.get("max_tokens") is not None else (64 if reasoning else 8)
    )
    if "disable_thinking" in overlay:
        disable_thinking = bool(overlay["disable_thinking"])
    else:
        disable_thinking = not reasoning
    if "strip_reasoning" in overlay:
        strip_reasoning = bool(overlay["strip_reasoning"])
    else:
        strip_reasoning = reasoning or disable_thinking
    if "stop" in overlay:
        raw_stop = overlay["stop"]
        stop = [str(item) for item in raw_stop] if isinstance(raw_stop, list) else None
    elif disable_thinking:
        stop = list(LIVE_STOP)
    else:
        stop = None
    return {
        "max_tokens": max_tokens,
        "disable_thinking": disable_thinking,
        "strip_reasoning": strip_reasoning,
        "stop": stop,
    }


def choice_instructions(state: dict[str, Any]) -> str:
    """Standing rules and rewards in the choice instruction slot."""
    labels = ", ".join(ACTIONS)
    return f"{play_rules(str(state['kind']))} {CHOICE_LEAD}: {labels}."


def choice_prompt(state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Board in state, standing rules in instructions, the same four moves a chat model can say."""
    facts = choice_facts(state)
    instructions = choice_instructions(state)
    questions = {
        "lab": {
            "type": "choice",
            "instructions": instructions,
            "criteria": direction_labels(),
        }
    }
    return facts, questions


class Policy:
    interface = "chat"

    def view(self, state: dict[str, Any]) -> str:
        return live_brief(state)

    def act(self, state: dict[str, Any]) -> tuple[str, float, int | None, int | None]:
        raise NotImplementedError


class ChatPolicy(Policy):
    interface = "chat"

    def __init__(self, complete: CompleteFn) -> None:
        self._complete = complete

    def act(self, state: dict[str, Any]) -> tuple[str, float, int | None, int | None]:
        return self._complete(live_system(str(state["kind"])), live_brief(state))


class ChoicePolicy(Policy):
    interface = "choice"

    def __init__(self, agent: Any) -> None:
        self._agent = agent

    def act(self, state: dict[str, Any]) -> tuple[str, float, int | None, int | None]:
        facts, questions = choice_prompt(state)
        started = time.perf_counter()
        payload = self._agent.predict(facts, questions)
        answer = (payload.get("answers") or {}).get("lab") or {}
        text = str(answer.get("choice") or "")
        raw_completion = payload.get("completion_tokens")
        raw_prompt = payload.get("prompt_tokens")
        tokens = int(raw_completion) if raw_completion is not None else 1
        prompt_tokens = int(raw_prompt) if raw_prompt is not None else None
        return text, (time.perf_counter() - started) * 1000.0, tokens, prompt_tokens
