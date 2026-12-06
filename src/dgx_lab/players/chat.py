"""Chat models (vLLM, OpenAI-compatible): the screen goes in, free reasoning comes out, a Move line is read."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from dgx_lab.games.observe import MOVE_PROTOCOL, snake_rules
from dgx_lab.games.sim import ACTIONS
from dgx_lab.players.base import Decision, MatchView, Player, model_observation

DEFAULT_MAX_TOKENS = 16
DEFAULT_TEMPERATURE = 0.0
REQUEST_TIMEOUT = 300.0

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_MOVE_LINE = re.compile(r"move\s*[:=\-]?\s*[\*`\"'\[\(]*\s*(north|south|east|west)\b", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(north|south|east|west)\s*\}", re.IGNORECASE)
_WORD = re.compile(r"\b(north|south|east|west)\b", re.IGNORECASE)


def play_decode(model: dict[str, Any]) -> dict[str, Any]:
    """Decode knobs from the model's `play:` YAML block. Nothing else restricts the model."""
    overlay = model.get("play") if isinstance(model.get("play"), dict) else {}
    thinking = overlay.get("thinking")
    return {
        "max_tokens": int(overlay.get("max_tokens") or DEFAULT_MAX_TOKENS),
        "temperature": float(overlay["temperature"])
        if overlay.get("temperature") is not None
        else DEFAULT_TEMPERATURE,
        "thinking": None if thinking is None else bool(thinking),
    }


def split_reasoning(text: str) -> tuple[str, str]:
    """Return (thought, answer). A reasoning block that never closed counts as thought only."""
    thoughts = [part.strip() for part in _THINK_BLOCK.findall(text)]
    answer = _THINK_BLOCK.sub("", text)
    open_tail = _THINK_OPEN.search(answer)
    if open_tail:
        thoughts.append(open_tail.group(0).replace("<think>", "", 1).strip())
        answer = answer[: open_tail.start()]
    return "\n\n".join(item for item in thoughts if item), answer.strip()


def parse_move(answer: str) -> str:
    """The move a reply commits to, or an empty string. Reasoning before the final Move line is ignored."""
    for pattern in (_MOVE_LINE, _BOXED):
        found = pattern.findall(answer)
        if found:
            return found[-1].lower()
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if lines:
        words = {word.lower() for word in _WORD.findall(lines[-1])}
        if len(words) == 1:
            return next(iter(words))
    return ""


def chat_messages(view: MatchView, observation_format: str = "structured") -> list[dict[str, str]]:
    rules = snake_rules(observation_format) if view.rules == snake_rules() else view.rules
    state_hint = (
        " State coordinates use x increasing east and y increasing north; the listed body runs head to tail."
        if observation_format != "screen" and view.observation
        else ""
    )
    return [
        {"role": "system", "content": f"{rules}{state_hint} {MOVE_PROTOCOL}"},
        {"role": "user", "content": model_observation(view, observation_format)},
    ]


class ChatPlayer(Player):
    interface = "chat"

    def __init__(
        self,
        *,
        model_id: str,
        served: str,
        decode: dict[str, Any],
        base_url: str,
        token: str,
        observation_format: str = "structured",
        client: httpx.Client | None = None,
    ) -> None:
        self.id = model_id
        self._served = served
        self._decode = decode
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._observation_format = observation_format
        self.observation_format = observation_format
        self._client = client

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}
        url = f"{self._base_url}/v1/chat/completions"
        if self._client is not None:
            response = self._client.post(url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=REQUEST_TIMEOUT) as http:
                response = http.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()

    def act(self, view: MatchView) -> Decision:
        payload: dict[str, Any] = {
            "model": self._served,
            "messages": chat_messages(view, self._observation_format),
            "max_tokens": self._decode["max_tokens"],
            "temperature": self._decode["temperature"],
        }
        if self._decode["thinking"] is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self._decode["thinking"]}
        started = time.perf_counter()
        try:
            body = self._post(payload)
        except (httpx.HTTPError, ValueError) as exc:
            return Decision(
                latency_ms=(time.perf_counter() - started) * 1000.0, error=f"{type(exc).__name__}: {exc}"
            )
        latency = (time.perf_counter() - started) * 1000.0
        message = ((body.get("choices") or [{}])[0]).get("message") or {}
        raw = str(message.get("content") or "")
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
        thought, answer = split_reasoning(raw)
        if reasoning:
            thought = f"{reasoning.strip()}\n\n{thought}".strip()
        move = parse_move(answer)
        usage = body.get("usage") or {}
        completion = usage.get("completion_tokens")
        prompt = usage.get("prompt_tokens")
        return Decision(
            move=move if move in ACTIONS else "",
            raw=raw,
            thought=thought,
            latency_ms=latency,
            completion_tokens=int(completion) if completion is not None else None,
            prompt_tokens=int(prompt) if prompt is not None else None,
            error=None if move else "no Move line in the reply",
        )
