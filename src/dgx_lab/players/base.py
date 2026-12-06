"""The only contract between a model architecture and the game."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Decision:
    """What a player answered. A player never touches the game state."""

    move: str = ""
    raw: str = ""
    thought: str = ""
    latency_ms: float = 0.0
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    error: str | None = None


@dataclass
class MatchView:
    """Everything a player may look at on its turn."""

    state: dict[str, Any]
    rules: str
    screen: str
    observation: str = ""
    history: list[str] = field(default_factory=list)


def model_observation(view: MatchView, observation_format: str = "structured") -> str:
    """Select the model input while retaining the visual screen for replay and legacy checkpoints."""
    if observation_format == "screen" or not view.observation:
        return view.screen
    return view.observation


class Player:
    """One model architecture playing Snake through its own native call."""

    id = "player"
    interface = "chat"
    observation_format = "structured"

    def act(self, view: MatchView) -> Decision:
        raise NotImplementedError
