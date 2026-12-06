"""One rules string and one board string for every model type."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from dgx_lab.games.sim import ACTIONS, safe_snake_moves
from dgx_lab.paths import data_root

LIVE_SYSTEM = "You are the player. Reply with exactly one word: north, south, east, or west."
SNAKE_RULES = (
    "Rules: the border and your body are walls. "
    "A neck reversal is illegal and you keep your current heading. "
    "Eating a pellet grows you, then the system places another pellet. "
    "Every two pellets starts the next level."
)
SNAKE_REWARD = (
    "Reward: pellet +1, each step -0.02, crash -1. Stay alive and keep eating. The life ends on a crash."
)
COURIER_RULES = (
    "Rules: walls and the edge block you and you stay put. "
    "Reaching the goal loads a larger map and places the next goal."
)
COURIER_REWARD = (
    "Reward: goal +1, each step -0.05, blocked moves waste a step. "
    "Reach as many goals as you can. Each goal loads the next map."
)


def play_rules(kind: str) -> str:
    if kind == "snake":
        return f"{SNAKE_RULES} {SNAKE_REWARD}"
    return f"{COURIER_RULES} {COURIER_REWARD}"


def live_system(kind: str) -> str:
    return f"{LIVE_SYSTEM} {play_rules(kind)}"


def board_text(state: dict[str, Any]) -> str:
    """Position, obstacles, target, heading, score, and level."""
    taken = int(state.get("steps_taken") or 0)
    clock = f"Steps taken {taken}."
    if state.get("max_steps") is not None:
        remaining = int(state["max_steps"]) - taken
        clock = f"Steps remaining {remaining}."
    hud = f"Score {int(state.get('score') or 0)}. Level {int(state.get('level') or 1)}. {clock}"
    if state["kind"] == "grid":
        walls = ", ".join(f"({x},{y})" for x, y in state["walls"]) or "none"
        x, y = state["position"]
        gx, gy = state["goal"]
        return (
            f"Courier on a {state['width']}x{state['height']} grid. "
            f"You ({x},{y}). Goal ({gx},{gy}). "
            f"Walls {walls}. {hud}"
        )
    body = ", ".join(f"({x},{y})" for x, y in state["snake"])
    hx, hy = state["snake"][0]
    fx, fy = state["food"]
    return (
        f"Snake on an {state['width']}x{state['height']} board. "
        f"Heading {state['direction']}. Head ({hx},{hy}). Body {body}. "
        f"Food ({fx},{fy}). {hud}"
    )


def observation(state: dict[str, Any]) -> str:
    return board_text(state)


def choice_facts(state: dict[str, Any]) -> str:
    return board_text(state)


def live_brief(state: dict[str, Any]) -> str:
    return board_text(state)


def live_view(state: dict[str, Any]) -> str:
    """Standing rules plus this turn's board. No per-move outcomes."""
    return f"{live_system(str(state['kind']))}\n\n{board_text(state)}"


def direction_labels() -> dict[str, str]:
    """The four moves, labeled as themselves. Effects stay inside the simulation."""
    return {action: action for action in ACTIONS}


SNAKE_PLAY_RULES = (
    "You are playing the classic game Snake. You are the snake: H is your head and o is your body. "
    "O is a pellet. # is a wall. On the map north is up, south is down, east is right, and west is left. "
    "Each turn you choose one direction to move. Moving into a wall or into your own body ends the game. "
    "You cannot turn straight back into your neck: that move is ignored and you keep your heading. "
    "Eating a pellet scores one point and makes you one cell longer, then a new pellet appears. "
    "Stay alive and eat as many pellets as you can."
)
SNAKE_STRUCTURED_RULES = (
    "You are playing classic Snake. The board border and your body block movement. "
    "Choose one direction each turn; moving into a wall or your body ends the game. "
    "You cannot reverse directly into the neck. Eating food grows the snake and places new food. "
    "Choose only from the listed immediate safe moves. Prefer moves that approach food while preserving room. "
    "Stay alive and eat as much food as possible."
)
MOVE_PROTOCOL = (
    "Output exactly one lowercase word: north, south, east, or west. Do not explain or add any other text."
)
RECENT_MOVES = 5


RULES_MAX_CHARS = 4000
_SAVED: dict[str, tuple[int, str | None]] = {}


def default_snake_rules(observation_format: str = "screen") -> str:
    return SNAKE_STRUCTURED_RULES if observation_format == "structured" else SNAKE_PLAY_RULES


def rules_path(root: Path | None = None) -> Path:
    """Edited arena rules: ``<lab>/arena/rules.json``. Absent means the defaults apply."""
    return (root or data_root()) / "arena" / "rules.json"


def rules_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def saved_rules(root: Path | None = None) -> str | None:
    """The edited rules text, or None. Cached by file mtime: chat players read it every move."""
    path = rules_path(root)
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    key = str(path)
    cached = _SAVED.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    text = data.get("rules") if isinstance(data, dict) else None
    value = text.strip() if isinstance(text, str) and text.strip() else None
    _SAVED[key] = (stamp, value)
    return value


def snake_rules(observation_format: str = "screen", root: Path | None = None) -> str:
    """The edited rules when saved, otherwise the default for this observation format."""
    return saved_rules(root) or default_snake_rules(observation_format)


def snake_screen(state: dict[str, Any], history: list[str] | None = None) -> str:
    """The same screen for every player: the map, the heading, and the last few moves."""
    width, height = state["width"], state["height"]
    head = tuple(state["snake"][0])
    body = {tuple(cell) for cell in state["snake"][1:]}
    food = tuple(state["food"])
    rows = []
    for y in range(height - 1, -1, -1):
        line = []
        for x in range(width):
            cell = (x, y)
            if cell == head:
                line.append("X" if state.get("crashed") else "H")
            elif cell in body:
                line.append("o")
            elif cell == food:
                line.append("O")
            elif x in {0, width - 1} or y in {0, height - 1}:
                line.append("#")
            else:
                line.append(".")
        rows.append("".join(line))
    recent = (history or [])[-RECENT_MOVES:]
    last = "; ".join(recent) if recent else "none yet"
    return (
        "\n".join(rows)
        + f"\n\nHeading: {state['direction']}. Score: {int(state.get('score') or 0)}. "
        + f"Length: {len(state['snake'])}.\nLast moves: {last}."
    )


def snake_observation(state: dict[str, Any]) -> str:
    """Coordinate-first state for decision models; body coordinates are ordered head to tail."""
    width, height = int(state["width"]), int(state["height"])
    body = ", ".join(f"({int(x)},{int(y)})" for x, y in state["snake"])
    hx, hy = (int(value) for value in state["snake"][0])
    fx, fy = (int(value) for value in state["food"])
    dx, dy = fx - hx, fy - hy
    safe = ", ".join(sorted(safe_snake_moves(state))) or "none"
    return (
        f"Board: {width} columns x {height} rows. x increases east; y increases north. "
        f"The outer border is a wall; playable x=1..{width - 2}, y=1..{height - 2}.\n"
        f"Heading: {state['direction']}. Head: ({hx},{hy}). "
        f"Body, head to tail: [{body}].\n"
        f"Food: ({fx},{fy}); offset from head: dx={dx}, dy={dy}.\n"
        f"Immediate safe moves: {safe}.\n"
        f"Score: {int(state.get('score') or 0)}. Level: {int(state.get('level') or 1)}. "
        f"Length: {len(state['snake'])}."
    )
