# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Teach the Laya choice head to play Snake from pathfinder demonstrations.

Demonstrations are real arena states. The label is the body-aware pathfinder move; the demonstrator sometimes
plays a different safe move so the head also sees positions a mistake leads to. Prompts are built with the same
code the arena uses, so training and play cannot drift apart.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from functools import partial
from typing import Any

from dgx_lab.games.match import run_match
from dgx_lab.games.observe import default_snake_rules
from dgx_lab.laya_fit import fit_laya, one_hot
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.players.base import Decision, MatchView, Player, model_observation
from dgx_lab.players.choice import MOVE_LABELS, ChoicePlayer, choice_questions, label_to_move
from dgx_lab.players.control import safe_moves, shortest_path_move

EXPLORE = 0.25


class Demonstrator(Player):
    """Plays mostly the shortest-path move, records the shortest-path move for every screen it sees."""

    id = "demonstrator"
    interface = "control"

    def __init__(self, rng: random.Random, sink: list[dict[str, Any]], explore: float = EXPLORE) -> None:
        self._rng = rng
        self._sink = sink
        self._explore = explore

    def act(self, view: MatchView) -> Decision:
        label = shortest_path_move(view.state)
        self._sink.append({"screen": view.screen, "observation": view.observation, "move": label})
        safe = safe_moves(view.state)
        move = self._rng.choice(safe) if safe and self._rng.random() < self._explore else label
        return Decision(move=move, raw=f"Move: {move}")


def collect_demonstrations(matches: int, *, seed: int, explore: float = EXPLORE) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(matches):
        run_match(Demonstrator(rng, rows, explore), seed=seed * 100_003 + index)
    return rows


def snake_prompt(
    screen: str,
    observation: str = "",
    observation_format: str = "screen",
) -> tuple[str, dict[str, Any]]:
    """Build the exact state and question sent by ChoicePlayer for a selected input format."""
    view = MatchView(state={}, rules=default_snake_rules(), screen=screen, observation=observation)
    spec = choice_questions(view, observation_format)["lab"]
    question = {"t": "choice", "ins": spec["instructions"], "crit": dict(spec["criteria"])}
    return model_observation(view, observation_format), question


def snake_items(
    rows: list[dict[str, Any]],
    tok: Any,
    cfg: dict[str, Any],
    *,
    observation_format: str = "screen",
) -> list[dict[str, Any]]:
    from laya.common import QTYPES, build_sequence, render_options

    labels = list(MOVE_LABELS.values())
    items: list[dict[str, Any]] = []
    for row in rows:
        state, question = snake_prompt(row["screen"], row.get("observation") or "", observation_format)
        target = one_hot(labels, MOVE_LABELS[row["move"]])
        if target is None:
            continue
        seq, markers = build_sequence(tok, state, question, int(cfg["max_len"]), int(cfg["head_max_len"]))
        if len(markers) != len(render_options(question)):
            continue
        items.append(
            {
                "ids": seq,
                "markers": markers,
                "qtype": QTYPES["choice"],
                "target": target,
                "label": target.index(1.0),
            }
        )
    return items


def move_accuracy(agent: Any, rows: list[dict[str, Any]], observation_format: str = "screen") -> float:
    player = ChoicePlayer(model_id="check", agent=agent, observation_format=observation_format)
    right = 0
    for row in rows:
        decision = player.act(
            MatchView(
                state={},
                rules=default_snake_rules(),
                screen=row["screen"],
                observation=row.get("observation") or "",
            )
        )
        right += int(label_to_move(decision.raw) == row["move"])
    return right / len(rows) if rows else 0.0


def evaluate_episodes(
    agent: Any,
    *,
    matches: int,
    seed: int,
    observation_format: str,
) -> dict[str, Any]:
    """Measure full-game outcomes on reproducible boards separate from fit demonstrations."""
    player = ChoicePlayer(model_id="snake-evaluation", agent=agent, observation_format=observation_format)
    rows = [run_match(player, seed=seed + index)["summary"] for index in range(max(0, int(matches)))]
    scores = [int(row["score"]) for row in rows]
    steps = [int(row["survival_steps"]) for row in rows]
    return {
        "matches": len(rows),
        "seed_start": int(seed),
        "mean_score": statistics.fmean(scores) if scores else 0.0,
        "median_score": statistics.median(scores) if scores else 0.0,
        "best_score": max(scores, default=0),
        "mean_survival_steps": statistics.fmean(steps) if steps else 0.0,
        "mean_legal_action_rate": (
            statistics.fmean(float(row["legal_action_rate"]) for row in rows) if rows else 0.0
        ),
        "crash_rate": (
            sum(row["end_reason"] in {"wall", "body"} for row in rows) / len(rows) if rows else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and evaluate Laya on Snake pathfinder demonstrations.")
    parser.add_argument("--matches", type=int, default=150)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-matches", type=int, default=20)
    parser.add_argument("--output", default=None)
    parser.add_argument("--observation-format", choices=("screen", "structured"), default="screen")
    parser.add_argument("--source", default="laya")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    output = args.output or ("laya-snake" if args.observation_format == "screen" else "laya-snake-structured")
    lab = ensure_data_layout(data_root())
    rows = collect_demonstrations(args.matches, seed=args.seed)
    held = collect_demonstrations(20, seed=args.seed + 1, explore=EXPLORE)[:400]
    print(f"{len(rows)} demonstrations, {len(held)} held out", flush=True)
    summary = fit_laya(
        dataset_id="snake-demonstrations",
        source_dir=lab / "models" / args.source,
        output_dir=lab / "models" / output,
        epochs=args.epochs,
        limit=args.limit,
        rows=rows,
        build_items=partial(snake_items, observation_format=args.observation_format),
    )
    import laya

    agent = laya.load(str(lab / "models" / output), device="cuda")
    accuracy = move_accuracy(agent, held, args.observation_format)
    episode_metrics = evaluate_episodes(
        agent,
        matches=args.eval_matches,
        seed=args.seed + 2_000_000,
        observation_format=args.observation_format,
    )
    summary["held_out_move_accuracy"] = accuracy
    summary["episode_evaluation"] = episode_metrics
    summary["observation_format"] = args.observation_format
    (lab / "models" / output / "fit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "items": summary["items"],
                "held_out_move_accuracy": accuracy,
                "episode_evaluation": episode_metrics,
                "seconds": summary["seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
