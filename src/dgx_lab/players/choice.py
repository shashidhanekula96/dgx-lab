"""Choice-head models (Laya in process, JEV over vLLM): the screen is the state, the four moves are the options."""

from __future__ import annotations

import time
from typing import Any

from dgx_lab.games.observe import snake_rules
from dgx_lab.games.sim import ACTIONS
from dgx_lab.players.base import Decision, MatchView, Player, model_observation

MOVE_LABELS = {
    "north": "north (up)",
    "south": "south (down)",
    "east": "east (right)",
    "west": "west (left)",
}


def choice_questions(view: MatchView, observation_format: str = "structured") -> dict[str, Any]:
    labels = ", ".join(MOVE_LABELS[action] for action in ACTIONS)
    rules = snake_rules(observation_format) if view.rules == snake_rules() else view.rules
    coordinates = (
        " State coordinates use x increasing east and y increasing north; the listed body runs head to tail."
        if observation_format != "screen" and view.observation
        else ""
    )
    return {
        "lab": {
            "type": "choice",
            "instructions": f"{rules}{coordinates} Pick your next move: {labels}.",
            "criteria": {label: label for label in MOVE_LABELS.values()},
        }
    }


def label_to_move(label: str) -> str:
    word = label.strip().split(" ", 1)[0].lower() if label.strip() else ""
    return word if word in ACTIONS else ""


class ChoicePlayer(Player):
    interface = "choice"

    def __init__(self, *, model_id: str, agent: Any, observation_format: str = "structured") -> None:
        self.id = model_id
        self._agent = agent
        self._observation_format = observation_format
        self.observation_format = observation_format

    def act(self, view: MatchView) -> Decision:
        started = time.perf_counter()
        try:
            payload = self._agent.predict(
                model_observation(view, self._observation_format),
                choice_questions(view, self._observation_format),
            )
        except Exception as exc:  # the head's runtime is foreign code; a bad call is a fault, not a crash
            return Decision(
                latency_ms=(time.perf_counter() - started) * 1000.0, error=f"{type(exc).__name__}: {exc}"
            )
        latency = (time.perf_counter() - started) * 1000.0
        answer = (payload.get("answers") or {}).get("lab") or {}
        label = str(answer.get("choice") or "")
        move = label_to_move(label)
        completion = payload.get("completion_tokens")
        prompt = payload.get("prompt_tokens")
        return Decision(
            move=move,
            raw=label,
            latency_ms=latency,
            completion_tokens=int(completion) if completion is not None else 1,
            prompt_tokens=int(prompt) if prompt is not None else None,
            error=None if move else f"unknown choice {label!r}",
        )
