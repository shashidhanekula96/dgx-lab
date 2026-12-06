# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Lab-authored episode, instruction, and tool-call sets. No download."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from dgx_lab.episodes import bfs_grid, bfs_snake, initial_state, observation

SPLITS = {"train": 80, "test": 20, "gold": 20}
KINDS = ("courier", "snake", "instruct-checks", "tool-calls")

_INSTRUCT = (
    {
        "prompt": "Reply with JSON only: an object with the key status set to refund.",
        "reference": '{"status": "refund"}',
        "checks": [
            {"type": "json_object"},
            {"type": "contains", "text": "refund"},
        ],
    },
    {
        "prompt": "In at most six words, say the parcel shipped. End with a period.",
        "reference": "The parcel shipped today.",
        "checks": [
            {"type": "max_words", "n": 6},
            {"type": "contains", "text": "shipped"},
            {"type": "ends_with", "text": "."},
        ],
    },
    {
        "prompt": "Reply with JSON only: an object named ticket with topic billing.",
        "reference": '{"ticket": "billing"}',
        "checks": [
            {"type": "json_object"},
            {"type": "contains", "text": "billing"},
        ],
    },
    {
        "prompt": "Use at most five words. Confirm the password reset. End with a period.",
        "reference": "Password reset is done.",
        "checks": [
            {"type": "max_words", "n": 5},
            {"type": "contains", "text": "reset"},
            {"type": "ends_with", "text": "."},
        ],
    },
)


def _record(
    dataset_id: str,
    task: str,
    split: str,
    index: int,
    reference: str,
    prompt: str,
    *,
    world: dict[str, Any] | None = None,
    checks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": f"{dataset_id}-{split}-{index}",
        "task": task,
        "split": split,
        "source": "lab-authored",
        "license": "lab-authored",
        "reference": reference,
        "messages": [{"role": "user", "content": prompt}],
    }
    if world is not None:
        row["world"] = world
    if checks is not None:
        row["checks"] = checks
    return row


def _courier_world(rng: random.Random) -> tuple[str, dict[str, Any]]:
    for _ in range(80):
        start_x = rng.randrange(0, 5)
        start = [start_x, 0]
        walls = [[start_x, 1]]
        for _extra in range(rng.randrange(0, 3)):
            cell = [rng.randrange(0, 5), rng.randrange(0, 5)]
            if cell != start and cell not in walls:
                walls.append(cell)
        candidates = [[x, y] for x in range(5) for y in range(5) if [x, y] != start and [x, y] not in walls]
        rng.shuffle(candidates)
        for goal in candidates:
            world = {
                "kind": "grid",
                "width": 5,
                "height": 5,
                "start": start,
                "goal": goal,
                "walls": walls,
                "max_steps": 8,
                "campaign": 2,
            }
            path = bfs_grid(world)
            if path and 2 <= len(path) <= 6:
                return ", ".join(path), world
    raise RuntimeError("could not build a courier board")


def _snake_world(rng: random.Random) -> tuple[str, dict[str, Any]]:
    for _ in range(60):
        y = rng.choice((2, 3, 4))
        x = rng.choice((3, 4))
        snake = [[x, y], [x - 1, y], [x - 2, y]]
        foods = [
            [fx, fy]
            for fx in range(1, 7)
            for fy in range(1, 7)
            if [fx, fy] not in snake and not (fy == y and fx > x)
        ]
        rng.shuffle(foods)
        for food in foods[:8]:
            world = {
                "kind": "snake",
                "width": 8,
                "height": 8,
                "snake": snake,
                "direction": "east",
                "food": food,
                "max_steps": 16,
                "campaign": 2,
            }
            path = bfs_snake(world)
            if path and 2 <= len(path) <= 10:
                return ", ".join(path), world
    raise RuntimeError("could not build a snake board")


def _prompt_for_world(world: dict[str, Any]) -> str:
    state = initial_state(world)
    if world["kind"] == "grid":
        lead = "Reach each goal. The system loads the next map. Each reply is one move."
    else:
        lead = "Eat each pellet. The system places the next one. Each reply is one move."
    return f"{lead}\n\n{observation(state)}"


def _tool_pair(index: int) -> tuple[str, str]:
    catalog = (
        ("refund_status", "order_id", "A"),
        ("track_shipment", "tracking_id", "ZX"),
        ("reset_password", "user", "sam"),
        ("open_ticket", "topic", "billing"),
    )
    name, arg, prefix = catalog[index % len(catalog)]
    value = f"{prefix}{index}"
    reference = json.dumps({"name": name, "arguments": {arg: value}}, separators=(",", ":"))
    prompt = (
        'Call exactly one function. Reply with JSON {"name", "arguments"}.\n'
        f"- {name}({arg})\n"
        f"Request {index}: use {arg} {value}."
    )
    return reference, prompt


def build_rows(kind: str, *, seed: int = 1) -> dict[str, list[dict[str, Any]]]:
    total = sum(SPLITS.values())
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    if kind == "courier":
        task = "decide"
        for _index in range(total):
            reference, world = _courier_world(rng)
            pool.append((reference, _prompt_for_world(world), world, None))
    elif kind == "snake":
        task = "decide"
        for _index in range(total):
            reference, world = _snake_world(rng)
            pool.append((reference, _prompt_for_world(world), world, None))
    elif kind == "instruct-checks":
        task = "instruct"
        for index in range(total):
            template = _INSTRUCT[index % len(_INSTRUCT)]
            prompt = f"Case {index}. {template['prompt']}"
            pool.append((template["reference"], prompt, None, list(template["checks"])))
    elif kind == "tool-calls":
        task = "toolcall"
        for index in range(total):
            reference, prompt = _tool_pair(index)
            pool.append((reference, prompt, None, None))
    else:
        raise ValueError(f"Unknown arena set: {kind}")
    rng.shuffle(pool)
    cursor = 0
    splits: dict[str, list[dict[str, Any]]] = {}
    for name, length in SPLITS.items():
        chunk = pool[cursor : cursor + length]
        cursor += length
        splits[name] = [
            _record(kind, task, name, index, reference, prompt, world=world, checks=checks)
            for index, (reference, prompt, world, checks) in enumerate(chunk)
        ]
    return splits


def write_splits(kind: str, dest_dir: Path, *, seed: int = 1) -> dict[str, int]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(kind, seed=seed)
    counts: dict[str, int] = {}
    for name, records in rows.items():
        path = dest_dir / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        counts[name] = len(records)
    return counts


def _splits_ready(dest_dir: Path) -> bool:
    for name, length in SPLITS.items():
        path = dest_dir / f"{name}.jsonl"
        if not path.exists():
            return False
        rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if rows != length:
            return False
    gold = dest_dir / "gold.jsonl"
    first_line = next((line for line in gold.read_text(encoding="utf-8").splitlines() if line.strip()), "")
    if not first_line:
        return False
    first = json.loads(first_line)
    if first.get("task") == "decide" and (first.get("world") or {}).get("campaign") != 2:
        return False
    return True


def materialize(kind: str, dest_dir: Path) -> None:
    if kind not in KINDS:
        raise ValueError(f"Unknown arena set: {kind}")
    if _splits_ready(dest_dir):
        return
    write_splits(kind, dest_dir)


def main() -> None:
    from dgx_lab.paths import data_root, ensure_data_layout

    lab = ensure_data_layout(data_root())
    for kind in KINDS:
        counts = write_splits(kind, lab / "datasets" / kind)
        print(f"{kind}: {counts}")


if __name__ == "__main__":
    main()
