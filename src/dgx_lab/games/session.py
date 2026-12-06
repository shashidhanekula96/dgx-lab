"""One life: the player returns a move, the simulation applies it, the session records the frame."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dgx_lab.games.observe import board_text, live_view
from dgx_lab.games.sim import (
    FOODS_PER_LEVEL,
    advance_courier,
    baseline_action,
    campaign_done,
    grant_steps,
    initial_state,
    levels_cleared,
    oracle_action,
    snapshot,
    spawn_food,
    step_state,
)
from dgx_lab.scoring import _norm

ActionFn = Callable[[dict[str, Any]], tuple[str, float, int | None, int | None]]
StepFn = Callable[[dict[str, Any]], None]
StopFn = Callable[[], bool]


def _frame(
    *,
    step: int,
    action: str | None,
    valid: bool,
    format_ok: bool,
    reward: float,
    latency: float,
    state: dict[str, Any],
    events: list[str],
    observation: str | None = None,
) -> dict[str, Any]:
    board = board_text(state)
    return {
        "step": step,
        "action": action,
        "valid": valid,
        "format_ok": format_ok,
        "reward": reward,
        "decision_latency_ms": latency,
        "level": state["level"],
        "score": state["score"],
        "events": events,
        "state": snapshot(state),
        "board": board,
        "observation": observation if observation is not None else board,
    }


def _within_budget(state: dict[str, Any], step: int) -> bool:
    limit = state.get("max_steps")
    if limit is None:
        return True
    return step < int(limit)


def play_episode(
    row: dict[str, Any],
    *,
    runner: str,
    act: ActionFn | None = None,
    on_step: StepFn | None = None,
    stop: StopFn | None = None,
) -> dict[str, Any]:
    """Play one life. The system advances food and maps; the runner only chooses actions."""
    world = row.get("world")
    if not isinstance(world, dict):
        raise ValueError("decide row is missing world")
    state = initial_state(world)
    kind = state["kind"]
    if runner not in {"oracle", "baseline", "endpoint", "decision"}:
        raise ValueError(f"Episode runner must be oracle, baseline, endpoint, or decision, not {runner}")
    transcript = [
        _frame(
            step=0,
            action=None,
            valid=True,
            format_ok=True,
            reward=0.0,
            latency=0.0,
            state=state,
            events=[],
            observation=live_view(state),
        )
    ]
    if on_step is not None:
        on_step(transcript[0])
    actions: list[str] = []
    decision_latencies: list[float] = []
    invalid = 0
    format_ok = True
    total_return = 0.0
    latency_ms = 0.0
    completion_tokens = 0
    prompt_tokens = 0
    saw_completion = False
    saw_prompt = False
    crashed = False
    stopped = False
    step = 0
    while _within_budget(state, step):
        if stop is not None and stop():
            stopped = True
            break
        if runner == "oracle":
            raw, latency, completion, prompt = oracle_action(state), 0.0, None, None
        elif runner == "baseline":
            raw, latency, completion, prompt = baseline_action(kind), 0.0, None, None
        else:
            if act is None:
                raise ValueError("live episode requires an action function")
            state["steps_taken"] = step
            raw, latency, completion, prompt = act(state)
        latency_ms += float(latency)
        decision_latencies.append(float(latency))
        if completion is not None:
            saw_completion = True
            completion_tokens += int(completion)
        if prompt is not None:
            saw_prompt = True
            prompt_tokens += int(prompt)
        outcome = step_state(state, raw)
        state = outcome["state"]
        actions.append(outcome["action"])
        if outcome["invalid"]:
            invalid += 1
        if not outcome["format_ok"]:
            format_ok = False
        total_return += float(outcome["reward"])
        crashed = bool(outcome["crashed"])
        events = list(outcome["events"])
        if kind == "snake" and outcome["success"] and not crashed:
            state["score"] = int(state["score"]) + 1
            previous_level = int(state["level"])
            state["level"] = 1 + int(state["score"]) // FOODS_PER_LEVEL
            state["done"] = campaign_done(state)
            if int(state["level"]) != previous_level:
                events.append("level")
        elif kind == "grid" and outcome["success"]:
            state["score"] = int(state["score"]) + 1
            state["level"] = int(state["score"])
            state["done"] = campaign_done(state)
            events.append("level")
        step += 1
        state["steps_taken"] = step
        transcript.append(
            _frame(
                step=step,
                action=outcome["action"],
                valid=not outcome["invalid"],
                format_ok=outcome["format_ok"],
                reward=outcome["reward"],
                latency=float(latency),
                state=state,
                events=events,
            )
        )
        if on_step is not None:
            on_step(transcript[-1])
        if crashed or state["done"]:
            break
        if kind == "snake" and outcome["success"]:
            state["food"] = spawn_food(state)
            state["done"] = False
            grant_steps(state)
        elif kind == "grid" and outcome["success"]:
            advance_courier(state)
        else:
            continue
        follow = _frame(
            step=step,
            action=None,
            valid=True,
            format_ok=True,
            reward=0.0,
            latency=0.0,
            state=state,
            events=["level"] if kind == "grid" else ["ate"],
        )
        transcript.append(follow)
        if on_step is not None:
            on_step(follow)
    if crashed:
        end_reason = "crash"
    elif stopped:
        end_reason = "stopped"
    elif campaign_done(state):
        end_reason = "cleared"
    else:
        end_reason = "budget"
    ok = campaign_done(state) and not crashed
    prediction = ", ".join(actions)
    reference = str(row.get("reference") or "")
    return {
        "prediction": prediction,
        "latency_ms": latency_ms,
        "completion_tokens": completion_tokens if saw_completion else None,
        "prompt_tokens": prompt_tokens if saw_prompt else None,
        "ok": ok,
        "exact": bool(reference) and _norm(prediction) == _norm(reference),
        "f1": 1.0 if ok else 0.0,
        "format_ok": format_ok and bool(actions),
        "episode_return": total_return,
        "invalid_actions": invalid,
        "steps": len(actions),
        "survival_steps": len(actions),
        "score": int(state["score"]),
        "levels_cleared": levels_cleared(state),
        "decision_latencies": decision_latencies,
        "transcript": transcript,
        "crashed": crashed,
        "end_reason": end_reason,
    }
