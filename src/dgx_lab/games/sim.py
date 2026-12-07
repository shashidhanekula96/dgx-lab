"""Pure Courier and Snake rules. No prompt text."""

from __future__ import annotations

from collections import deque
from typing import Any

ACTIONS = ("north", "south", "east", "west")
DELTA = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
GRID_STEP_COST = 0.05
GRID_GOAL_BONUS = 1.0
SNAKE_STEP_COST = 0.02
SNAKE_FOOD_BONUS = 1.0
SNAKE_CRASH_PENALTY = 1.0
FOODS_PER_LEVEL = 2
DEFAULT_FOODS_TARGET = 2
DEFAULT_GOALS_TARGET = 2


def parse_action(text: str) -> str:
    cleaned = text.strip().lower()
    if not cleaned:
        return ""
    tokens = [part.strip(".,:;\"'`") for part in cleaned.replace(",", " ").split()]
    for token in tokens:
        if token in ACTIONS:
            return token
    return tokens[0] if tokens else ""


def _stored_target(world: dict[str, Any], key: str, default: int) -> int:
    if key not in world or world[key] is None:
        return default
    return int(world[key])


def _stored_cap(world: dict[str, Any]) -> int | None:
    if "step_cap" not in world or world.get("step_cap") is None:
        return None
    return int(world["step_cap"])


def _stored_steps(world: dict[str, Any], default: int) -> int | None:
    if "max_steps" in world and world["max_steps"] is None:
        return None
    return int(world.get("max_steps") or default)


def open_ended_world(world: dict[str, Any]) -> dict[str, Any]:
    """A life that runs until a crash. No campaign target and no step budget."""
    live = dict(world)
    live["foods_target"] = 0
    live["goals_target"] = 0
    live["max_steps"] = None
    live["step_cap"] = None
    return live


def baseline_action(kind: str) -> str:
    if kind == "snake":
        return "east"
    if kind == "grid":
        return "north"
    raise ValueError(f"Unknown world kind: {kind}")


def _cell(value: Any) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Expected a [x, y] cell, got {value!r}")
    return int(value[0]), int(value[1])


def _cells(value: Any) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        raise ValueError("Expected a list of cells")
    return [_cell(item) for item in value]


def initial_state(world: dict[str, Any]) -> dict[str, Any]:
    kind = str(world.get("kind") or "")
    if kind == "grid":
        return {
            "kind": "grid",
            "width": int(world["width"]),
            "height": int(world["height"]),
            "walls": _cells(world.get("walls") or []),
            "goal": _cell(world["goal"]),
            "position": _cell(world["start"]),
            "max_steps": _stored_steps(world, 8),
            "done": False,
            "crashed": False,
            "score": 0,
            "level": 1,
            "goals_target": _stored_target(world, "goals_target", DEFAULT_GOALS_TARGET),
            "steps_taken": 0,
            "step_cap": _stored_cap(world),
        }
    if kind == "snake":
        return {
            "kind": "snake",
            "width": int(world["width"]),
            "height": int(world["height"]),
            "snake": _cells(world["snake"]),
            "food": _cell(world["food"]),
            "direction": str(world.get("direction") or "east"),
            "max_steps": _stored_steps(world, 16),
            "done": False,
            "crashed": False,
            "score": 0,
            "level": 1,
            "foods_target": _stored_target(world, "foods_target", DEFAULT_FOODS_TARGET),
            "steps_taken": 0,
            "step_cap": _stored_cap(world),
        }
    raise ValueError(f"Unknown world kind: {kind}")


def _inside(width: int, height: int, cell: tuple[int, int]) -> bool:
    x, y = cell
    return 0 <= x < width and 0 <= y < height


def _interior(width: int, height: int, cell: tuple[int, int]) -> bool:
    x, y = cell
    return 1 <= x <= width - 2 and 1 <= y <= height - 2


def safe_snake_moves(state: dict[str, Any]) -> list[str]:
    """Moves that avoid an immediate wall, body, or neck collision in a Snake state."""
    head = state["snake"][0]
    occupied = {tuple(cell) for cell in state["snake"][:-1]}
    heading = str(state["direction"])
    safe: list[str] = []
    for action in ACTIONS:
        if action == OPPOSITE[heading]:
            continue
        dx, dy = DELTA[action]
        nxt = (int(head[0]) + dx, int(head[1]) + dy)
        if _interior(int(state["width"]), int(state["height"]), nxt) and nxt not in occupied:
            safe.append(action)
    return safe


def step_state(state: dict[str, Any], action: str) -> dict[str, Any]:
    """Advance one ply. Unknown words stay put and fail format."""
    kind = state["kind"]
    token = parse_action(action)
    format_ok = token in ACTIONS
    if kind == "grid":
        return _step_grid(state, token, format_ok)
    if kind == "snake":
        return _step_snake(state, token, format_ok)
    raise ValueError(f"Unknown world kind: {kind}")


def _step_grid(state: dict[str, Any], token: str, format_ok: bool) -> dict[str, Any]:
    position = state["position"]
    invalid = not format_ok
    events = ["invalid"] if not format_ok else []
    if format_ok:
        dx, dy = DELTA[token]
        nxt = (position[0] + dx, position[1] + dy)
        walls = set(state["walls"])
        if not _inside(state["width"], state["height"], nxt) or nxt in walls:
            invalid = True
            events = ["blocked"]
        else:
            position = nxt
            events = ["moved"]
    success = position == state["goal"]
    if success:
        events = ["moved", "goal"]
    reward = -GRID_STEP_COST + (GRID_GOAL_BONUS if success else 0.0)
    nxt_state = {**state, "position": position, "done": success, "crashed": False}
    return {
        "state": nxt_state,
        "reward": reward,
        "invalid": invalid,
        "format_ok": format_ok,
        "success": success,
        "crashed": False,
        "action": token,
        "events": events,
    }


def _step_snake(state: dict[str, Any], token: str, format_ok: bool) -> dict[str, Any]:
    heading = str(state["direction"])
    invalid = not format_ok
    events: list[str] = []
    if not format_ok:
        events.append("invalid")
    if not format_ok or token == OPPOSITE.get(heading):
        invalid = True
        move = heading
        if format_ok:
            events = ["blocked"]
    else:
        move = token
    head = state["snake"][0]
    dx, dy = DELTA[move]
    nxt = (head[0] + dx, head[1] + dy)
    food = state["food"]
    eating = nxt == food and _interior(state["width"], state["height"], nxt)
    body = list(state["snake"])
    occupied = body if eating else body[:-1]
    crashed = (not _interior(state["width"], state["height"], nxt)) or nxt in occupied
    if crashed:
        cause = "wall" if not _interior(state["width"], state["height"], nxt) else "body"
        reward = -SNAKE_STEP_COST - SNAKE_CRASH_PENALTY
        nxt_state = {
            **state,
            "snake": [nxt] + body[:-1],
            "direction": move,
            "done": True,
            "crashed": True,
        }
        return {
            "state": nxt_state,
            "reward": reward,
            "invalid": invalid,
            "format_ok": format_ok,
            "success": False,
            "crashed": True,
            "action": token,
            "events": events + ["crash", cause],
        }
    new_body = [nxt] + (body if eating else body[:-1])
    reward = -SNAKE_STEP_COST + (SNAKE_FOOD_BONUS if eating else 0.0)
    nxt_state = {
        **state,
        "snake": new_body,
        "direction": move,
        "done": eating,
        "crashed": False,
    }
    if eating:
        events = events + ["moved", "ate"]
    else:
        events = events + ["moved"]
    return {
        "state": nxt_state,
        "reward": reward,
        "invalid": invalid,
        "format_ok": format_ok,
        "success": eating,
        "crashed": False,
        "action": token,
        "events": events,
    }


def snapshot(state: dict[str, Any]) -> dict[str, Any]:
    if state["kind"] == "grid":
        return {
            "kind": "grid",
            "width": state["width"],
            "height": state["height"],
            "walls": [list(cell) for cell in state["walls"]],
            "goal": list(state["goal"]),
            "position": list(state["position"]),
            "score": int(state.get("score") or 0),
            "level": int(state.get("level") or 1),
        }
    return {
        "kind": "snake",
        "width": state["width"],
        "height": state["height"],
        "snake": [list(cell) for cell in state["snake"]],
        "food": list(state["food"]),
        "direction": state["direction"],
        "alive": not state["crashed"],
        "score": int(state.get("score") or 0),
        "level": int(state.get("level") or 1),
    }


def trace_actions(reference: str) -> list[str]:
    return [parse_action(part) for part in reference.split(",") if part.strip()]


def _bfs_grid_state(state: dict[str, Any]) -> list[str] | None:
    start = state["position"]
    goal = state["goal"]
    walls = set(state["walls"])
    width, height = state["width"], state["height"]
    queue: deque[tuple[tuple[int, int], list[str]]] = deque([(start, [])])
    seen = {start}
    while queue:
        cell, path = queue.popleft()
        if cell == goal and path:
            return path
        for action in ACTIONS:
            dx, dy = DELTA[action]
            nxt = (cell[0] + dx, cell[1] + dy)
            if nxt in seen or nxt in walls or not _inside(width, height, nxt):
                continue
            seen.add(nxt)
            queue.append((nxt, path + [action]))
    return None


def bfs_grid(world: dict[str, Any]) -> list[str] | None:
    return _bfs_grid_state(initial_state(world))


def _bfs_snake_state(state: dict[str, Any], *, max_depth: int = 12) -> list[str] | None:
    body = tuple(state["snake"])
    heading = state["direction"]
    food = state["food"]
    width, height = state["width"], state["height"]
    queue: deque[tuple[tuple[tuple[int, int], ...], str, list[str]]] = deque([(body, heading, [])])
    seen = {(body, heading)}
    while queue:
        current, face, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for action in ACTIONS:
            if action == OPPOSITE[face]:
                continue
            head = current[0]
            dx, dy = DELTA[action]
            nxt = (head[0] + dx, head[1] + dy)
            eating = nxt == food
            if not _interior(width, height, nxt):
                continue
            occupied = current if eating else current[:-1]
            if nxt in occupied:
                continue
            new_body = (nxt,) + (current if eating else current[:-1])
            new_path = path + [action]
            if eating:
                return new_path
            key = (new_body, action)
            if key in seen:
                continue
            seen.add(key)
            queue.append((new_body, action, new_path))
    return None


def bfs_snake(world: dict[str, Any], *, max_depth: int = 12) -> list[str] | None:
    return _bfs_snake_state(initial_state(world), max_depth=max_depth)


def oracle_action(state: dict[str, Any]) -> str:
    if state["kind"] == "grid":
        path = _bfs_grid_state(state)
    else:
        path = _bfs_snake_state(state)
    if not path:
        return baseline_action(str(state["kind"]))
    return path[0]


def spawn_food(state: dict[str, Any]) -> tuple[int, int]:
    body = set(state["snake"])
    best: tuple[int, int] | None = None
    best_len = 10**9
    for y in range(1, state["height"] - 1):
        for x in range(1, state["width"] - 1):
            cell = (x, y)
            if cell in body:
                continue
            probe = {**state, "food": cell, "done": False, "crashed": False}
            path = _bfs_snake_state(probe)
            if path is None:
                continue
            if len(path) < best_len:
                best = cell
                best_len = len(path)
                if best_len <= 2:
                    return cell
    if best is not None:
        return best
    for y in range(1, state["height"] - 1):
        for x in range(1, state["width"] - 1):
            if (x, y) not in body:
                return (x, y)
    return state["food"]


def advance_courier(state: dict[str, Any]) -> None:
    width = int(state["width"]) + 2
    height = int(state["height"]) + 2
    state["width"] = width
    state["height"] = height
    state["position"] = (0, 0)
    walls = [(0, 1)]
    if int(state["score"]) >= 4 and width > 4:
        walls.append((2, 1))
    state["walls"] = walls
    state["goal"] = (min(2, width - 1), 0)
    state["done"] = False
    grant_steps(state)
    state["level"] = int(state["score"]) + 1


def campaign_done(state: dict[str, Any]) -> bool:
    if state["kind"] == "snake":
        target = int(state["foods_target"])
    else:
        target = int(state["goals_target"])
    return target > 0 and int(state.get("score") or 0) >= target


def grant_steps(state: dict[str, Any]) -> None:
    if state.get("max_steps") is None:
        return
    nxt = int(state["max_steps"]) + 8
    cap = state.get("step_cap")
    if cap is not None:
        nxt = min(nxt, int(cap))
    state["max_steps"] = nxt


def levels_cleared(state: dict[str, Any]) -> int:
    score = int(state.get("score") or 0)
    if state["kind"] == "snake":
        return score // FOODS_PER_LEVEL
    return score
