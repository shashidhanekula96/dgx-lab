"""One regular Snake match. A player returns a decision; the simulation applies it; the match logs it."""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dgx_lab.games.observe import rules_sha, saved_rules, snake_observation, snake_rules, snake_screen
from dgx_lab.games.sim import (
    ACTIONS,
    DELTA,
    FOODS_PER_LEVEL,
    initial_state,
    snapshot,
    step_state,
)
from dgx_lab.players.base import Decision, MatchView, Player

BOARD_SIZE = 10
STARVE_AFTER = 500
SCHEMA = 2


FrameFn = Callable[[dict[str, Any]], None]
StopFn = Callable[[], bool]


def new_snake_world(rng: random.Random, size: int = BOARD_SIZE) -> dict[str, Any]:
    """A fresh board: random start, random heading, random pellet. Edge cells are walls."""
    lo, hi = 3, size - 4
    for _ in range(200):
        heading = rng.choice(ACTIONS)
        dx, dy = DELTA[heading]
        x = rng.randint(lo, hi)
        y = rng.randint(lo, hi)
        body = [[x - dx * i, y - dy * i] for i in range(3)]
        tail = body[-1]
        if all(1 <= cx <= size - 2 and 1 <= cy <= size - 2 for cx, cy in body) and tail != [x, y]:
            world = {
                "kind": "snake",
                "width": size,
                "height": size,
                "snake": body,
                "direction": heading,
                "food": [0, 0],
                "foods_target": 0,
                "goals_target": 0,
                "max_steps": None,
                "step_cap": None,
            }
            state = initial_state(world)
            world["food"] = list(random_free_cell(state, rng) or (1, 1))
            return world
    raise RuntimeError("could not build a Snake board")


def random_free_cell(state: dict[str, Any], rng: random.Random) -> tuple[int, int] | None:
    body = {tuple(cell) for cell in state["snake"]}
    free = [
        (x, y)
        for y in range(1, state["height"] - 1)
        for x in range(1, state["width"] - 1)
        if (x, y) not in body
    ]
    return rng.choice(free) if free else None


def _outcome_label(events: list[str], move: str) -> str:
    if "crash" in events:
        return f"{move}: crashed into {'the wall' if 'wall' in events else 'your own body'}"
    if "invalid" in events:
        return "no move understood: kept heading"
    if "blocked" in events:
        return f"{move}: ignored, you cannot turn back into your neck"
    if "ate" in events:
        return f"{move}: ate a pellet"
    return f"{move}: moved"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _frame(
    *,
    step: int,
    state: dict[str, Any],
    history: list[str],
    action: str | None = None,
    reward: float = 0.0,
    events: list[str] | None = None,
    decision: Decision | None = None,
    valid: bool = True,
    observation_format: str = "structured",
) -> dict[str, Any]:
    board = snake_screen(state, history)
    return {
        "step": step,
        "action": action,
        "valid": valid,
        "format_ok": True,
        "reward": reward,
        "decision_latency_ms": decision.latency_ms if decision else 0.0,
        "score": int(state.get("score") or 0),
        "level": int(state.get("level") or 1),
        "length": len(state["snake"]),
        "events": events or [],
        "state": snapshot(state),
        "board": board,
        "observation": board if observation_format == "screen" else snake_observation(state),
        "raw": decision.raw if decision else "",
        "thought": decision.thought if decision else "",
        "error": decision.error if decision else None,
    }


def run_match(
    player: Player,
    *,
    seed: int | None = None,
    on_frame: FrameFn | None = None,
    stop: StopFn | None = None,
    starve_after: int = STARVE_AFTER,
    root: Path | None = None,
) -> dict[str, Any]:
    """Play one Snake life to the end. The result is the schema-2 summary plus the full trace."""
    seed = int(seed) if seed is not None else random.SystemRandom().randrange(2**31)
    rng = random.Random(seed)
    world = new_snake_world(rng)
    state = initial_state(world)
    observation_format = str(getattr(player, "observation_format", "structured"))
    # The rules are fixed for the whole life, so an edit saved mid-match does not change it.
    rules_edited = saved_rules(root) is not None
    rules = snake_rules(observation_format, root)
    history: list[str] = []
    trace: list[dict[str, Any]] = []
    first = _frame(step=0, state=state, history=history, observation_format=observation_format)
    trace.append(first)
    if on_frame is not None:
        on_frame(first)

    latencies: list[float] = []
    completion_tokens = 0
    prompt_tokens = 0
    saw_completion = False
    saw_prompt = False
    unparsable = 0
    faults = 0
    reversals = 0
    total_return = 0.0
    since_pellet = 0
    step = 0
    end_reason = "stopped"
    started = time.perf_counter()
    while True:
        if stop is not None and stop():
            end_reason = "stopped"
            break
        view = MatchView(
            state=state,
            rules=rules,
            screen=snake_screen(state, history),
            observation=snake_observation(state),
            history=list(history),
        )
        decision = player.act(view)
        latencies.append(float(decision.latency_ms))
        if decision.completion_tokens is not None:
            saw_completion = True
            completion_tokens += int(decision.completion_tokens)
        if decision.prompt_tokens is not None:
            saw_prompt = True
            prompt_tokens += int(decision.prompt_tokens)
        move = decision.move if decision.move in ACTIONS else ""
        if decision.error:
            faults += 1
        if not move:
            unparsable += 1
        outcome = step_state(state, move)
        state = outcome["state"]
        events = list(outcome["events"])
        if "blocked" in events:
            reversals += 1
        total_return += float(outcome["reward"])
        step += 1
        state["steps_taken"] = step
        ate = bool(outcome["success"]) and not outcome["crashed"]
        if ate:
            state["score"] = int(state["score"]) + 1
            previous_level = int(state.get("level") or 1)
            state["level"] = 1 + int(state["score"]) // FOODS_PER_LEVEL
            if state["level"] > previous_level:
                events.append("level")
            since_pellet = 0
        else:
            since_pellet += 1
        history.append(_outcome_label(events, move or "?"))
        frame = _frame(
            step=step,
            state=state,
            history=history,
            observation_format=observation_format,
            action=move or None,
            reward=float(outcome["reward"]),
            events=events,
            decision=decision,
            valid=not outcome["invalid"],
        )
        trace.append(frame)
        if on_frame is not None:
            on_frame(frame)
        if outcome["crashed"]:
            end_reason = "wall" if "wall" in events else "body"
            break
        if ate:
            cell = random_free_cell(state, rng)
            if cell is None:
                end_reason = "won"
                break
            state["food"] = cell
            state["done"] = False
            follow_events = ["pellet"] + (["level"] if "level" in events else [])
            follow = _frame(
                step=step,
                state=state,
                history=history,
                events=follow_events,
                observation_format=observation_format,
            )
            trace.append(follow)
            if on_frame is not None:
                on_frame(follow)
        if since_pellet >= starve_after:
            end_reason = "starved"
            break
    wall_s = time.perf_counter() - started
    decided = [value for value in latencies if value > 0]
    summary = {
        "schema": SCHEMA,
        "game": "snake",
        "player": player.id,
        "interface": player.interface,
        "seed": seed,
        "rules_sha": rules_sha(rules),
        "rules_edited": rules_edited,
        "end_reason": end_reason,
        "score": int(state["score"]),
        "level": int(state.get("level") or 1),
        "levels_cleared": max(0, int(state.get("level") or 1) - 1),
        "length": len(state["snake"]),
        "steps": step,
        "survival_steps": step,
        "episode_return": total_return,
        "unparsable_moves": unparsable,
        "faults": faults,
        "reversal_attempts": reversals,
        "legal_action_rate": 1.0 - (unparsable + reversals) / step if step else 0.0,
        "mean_decision_latency_ms": statistics.fmean(decided) if decided else 0.0,
        "p50_decision_latency_ms": _percentile(decided, 0.50),
        "p95_decision_latency_ms": _percentile(decided, 0.95),
        "completion_tokens": completion_tokens if saw_completion else None,
        "prompt_tokens": prompt_tokens if saw_prompt else None,
        "tokens_per_second": (completion_tokens / wall_s) if saw_completion and wall_s > 0 else 0.0,
        "crashed": end_reason in {"wall", "body"},
    }
    return {"summary": summary, "trace": trace}
