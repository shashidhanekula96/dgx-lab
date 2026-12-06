"""Scripted players for a floor, random baseline, and body-aware pathfinding reference."""

from __future__ import annotations

import random
from collections import deque
from typing import Any

from dgx_lab.games.sim import ACTIONS, DELTA, bfs_snake, safe_snake_moves
from dgx_lab.players.base import Decision, MatchView, Player

CONTROL_PREFIX = "control-"
CONTROLS = {
    "oracle": "Pathfinder (heuristic)",
    "random": "Random",
    "straight": "Straight line",
}


def _interior(state: dict[str, Any], cell: tuple[int, int]) -> bool:
    return 1 <= cell[0] <= state["width"] - 2 and 1 <= cell[1] <= state["height"] - 2


def _step(cell: tuple[int, int], action: str) -> tuple[int, int]:
    dx, dy = DELTA[action]
    return cell[0] + dx, cell[1] + dy


def safe_moves(state: dict[str, Any]) -> list[str]:
    return safe_snake_moves(state)


def _reach(state: dict[str, Any], start: tuple[int, int], blocked: set[tuple[int, int]]) -> int:
    seen = {start}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for action in ACTIONS:
            nxt = _step(cell, action)
            if nxt in seen or nxt in blocked or not _interior(state, nxt):
                continue
            seen.add(nxt)
            queue.append(nxt)
    return len(seen)


def _project_body(state: dict[str, Any], action: str) -> list[tuple[int, int]]:
    """Body after a safe move, accounting for the tail vacating unless food is eaten."""
    old = [tuple(cell) for cell in state["snake"]]
    nxt = _step(old[0], action)
    return [nxt, *old] if nxt == tuple(state["food"]) else [nxt, *old[:-1]]


def _room_after_move(state: dict[str, Any], action: str) -> int:
    body = _project_body(state, action)
    # Flood fill from the projected head through cells not occupied by its body or border.
    eating = _step(tuple(state["snake"][0]), action) == tuple(state["food"])
    occupied = body[1:] if eating else body[1:-1]
    return _reach(state, body[0], set(occupied))


def shortest_path_move(state: dict[str, Any]) -> str:
    """Use a body-aware route to food; otherwise choose the safe move with most reachable room."""
    path = bfs_snake(state, max_depth=12)
    if path:
        return path[0]

    safe = safe_moves(state)
    if not safe:
        return str(state["direction"])
    head = tuple(state["snake"][0])
    food = tuple(state["food"])
    return max(
        safe,
        key=lambda action: (
            _room_after_move(state, action),
            -abs(_step(head, action)[0] - food[0]) - abs(_step(head, action)[1] - food[1]),
        ),
    )


class ControlPlayer(Player):
    interface = "control"
    observation_format = "screen"

    def __init__(self, kind: str, *, seed: int | None = None) -> None:
        if kind not in CONTROLS:
            raise ValueError(f"Unknown control: {kind}")
        self.kind = kind
        self.id = f"{CONTROL_PREFIX}{kind}"
        self._rng = random.Random(seed)

    def act(self, view: MatchView) -> Decision:
        state = view.state
        if self.kind == "oracle":
            move = shortest_path_move(state)
        elif self.kind == "random":
            move = self._rng.choice(list(ACTIONS))
        else:
            move = str(state["direction"])
        return Decision(move=move, raw=f"Move: {move}")


def is_control(model_id: str) -> bool:
    return model_id.startswith(CONTROL_PREFIX)


def control_for(model_id: str, seed: int | None = None) -> ControlPlayer:
    """Scripted players ignore the rules text. A seed makes the random control repeatable."""
    return ControlPlayer(model_id[len(CONTROL_PREFIX) :], seed=seed)


def control_cards() -> list[dict[str, Any]]:
    return [
        {
            "id": f"{CONTROL_PREFIX}{kind}",
            "name": name,
            "engine": "control",
            "served_name": None,
            "serving": True,
            "expected_runner": None,
            "interface": "control",
        }
        for kind, name in CONTROLS.items()
    ]
