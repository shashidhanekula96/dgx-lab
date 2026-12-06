"""Pick the adapter for a catalog model from its engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx

from dgx_lab.jev import JevClient
from dgx_lab.players.base import Player
from dgx_lab.players.chat import ChatPlayer, play_decode
from dgx_lab.players.choice import ChoicePlayer
from dgx_lab.players.control import control_for, is_control

LayaLoader = Callable[[str, str], Any]


def play_interface(model: dict[str, Any]) -> str:
    """`chat`, `choice`, or `control`. The engine decides; nothing in the game does."""
    engine = str(model.get("engine") or "")
    if engine in {"laya", "jev"}:
        return "choice"
    if engine in {"vllm", "ollama", "openai"}:
        return "chat"
    if engine == "control":
        return "control"
    raise ValueError(f"{model.get('id') or 'model'} has no play interface")


def build_player(
    model: dict[str, Any],
    *,
    base_url: str,
    token: str,
    client: httpx.Client | None = None,
    load_laya: LayaLoader | None = None,
    seed: int | None = None,
) -> Player:
    model_id = str(model["id"])
    if is_control(model_id):
        return control_for(model_id, seed)
    interface = play_interface(model)
    served = str(model.get("served_name") or model_id)
    play = model.get("play") if isinstance(model.get("play"), dict) else {}
    observation_format = str(play.get("observation_format") or "structured")
    if interface == "chat":
        return ChatPlayer(
            model_id=model_id,
            served=served,
            decode=play_decode(model),
            base_url=base_url,
            token=token,
            observation_format=observation_format,
            client=client,
        )
    if str(model.get("engine")) == "jev":
        agent = JevClient(
            str(model["local_dir"]),
            base_url=base_url,
            token=token,
            served_name=served,
            client=client,
        )
        return ChoicePlayer(model_id=model_id, agent=agent, observation_format=observation_format)
    if load_laya is None:
        raise ValueError("a Laya loader is required for in-process decision models")
    agent = load_laya(str(model["local_dir"]), str(model.get("subfolder") or ""))
    return ChoicePlayer(model_id=model_id, agent=agent, observation_format=observation_format)
