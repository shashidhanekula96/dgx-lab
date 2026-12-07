# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Episode games, instruction checks, and tool-call scores."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dgx_lab.api.app import create_app
from dgx_lab.arena_corpus import _INSTRUCT, _snake_world
from dgx_lab.campaign_policies import choice_prompt
from dgx_lab.episodes import (
    GRID_GOAL_BONUS,
    GRID_STEP_COST,
    SNAKE_FOOD_BONUS,
    SNAKE_STEP_COST,
    baseline_action,
    bfs_grid,
    initial_state,
    live_brief,
    live_view,
    open_ended_world,
    parse_action,
    play_episode,
    step_state,
)
from dgx_lab.libraries import get_library
from dgx_lab.pipeline import _life_metrics, run_pipeline
from dgx_lab.scoring import aggregate_metrics, score_case, score_instruct, score_tool


def _grid_row() -> dict:
    world = {
        "kind": "grid",
        "width": 5,
        "height": 5,
        "start": [0, 0],
        "goal": [2, 0],
        "walls": [[0, 1]],
        "max_steps": 8,
    }
    path = bfs_grid(world)
    assert path == ["east", "east"]
    return {
        "id": "courier-gold-0",
        "task": "decide",
        "reference": ", ".join(path or []),
        "world": world,
        "messages": [{"role": "user", "content": "Reach the goal."}],
    }


def _snake_row() -> dict:
    world = {
        "kind": "snake",
        "width": 8,
        "height": 8,
        "snake": [[3, 3], [2, 3], [1, 3]],
        "direction": "east",
        "food": [3, 5],
        "max_steps": 16,
    }
    return {
        "id": "snake-gold-0",
        "task": "decide",
        "reference": "north, north",
        "world": world,
        "messages": [{"role": "user", "content": "Eat the food."}],
    }


def test_courier_oracle_and_baseline() -> None:
    row = _grid_row()
    oracle = play_episode(row, runner="oracle")
    assert oracle["ok"] is True
    assert oracle["score"] == 2
    assert oracle["levels_cleared"] == 2
    assert oracle["survival_steps"] == 4
    assert oracle["invalid_actions"] == 0
    assert oracle["episode_return"] == pytest.approx(GRID_GOAL_BONUS * 2 - GRID_STEP_COST * 4)
    assert oracle["transcript"][0]["action"] is None
    assert any(step["action"] is None and step["step"] > 0 for step in oracle["transcript"])
    assert oracle["transcript"][1]["decision_latency_ms"] == 0
    baseline = play_episode(row, runner="baseline")
    assert baseline_action("grid") == "north"
    assert baseline["ok"] is False
    assert baseline["score"] == 0
    assert baseline["invalid_actions"] == baseline["steps"]
    assert baseline["format_ok"] is True


def test_snake_oracle_baseline_and_neck() -> None:
    row = _snake_row()
    oracle = play_episode(row, runner="oracle")
    assert oracle["ok"] is True
    assert oracle["crashed"] is False
    assert oracle["score"] == 2
    assert oracle["levels_cleared"] == 1
    assert oracle["invalid_actions"] == 0
    assert oracle["episode_return"] == pytest.approx(
        SNAKE_FOOD_BONUS * 2 - SNAKE_STEP_COST * oracle["survival_steps"]
    )
    baseline = play_episode(row, runner="baseline")
    assert baseline_action("snake") == "east"
    assert baseline["ok"] is False
    assert baseline["crashed"] is True
    state = initial_state(row["world"])
    turned = step_state(state, "west")
    assert turned["invalid"] is True
    assert turned["state"]["direction"] == "east"
    assert turned["state"]["snake"][0] == (4, 3)


def test_instruction_and_tool_scores() -> None:
    for template in _INSTRUCT:
        scored = score_instruct(template["reference"], template["reference"], list(template["checks"]))
        assert scored["ok"] is True
        assert scored["instruction_accuracy"] == 1.0
    partial = score_instruct("ok", _INSTRUCT[0]["reference"], list(_INSTRUCT[0]["checks"]))
    assert partial["ok"] is False
    assert partial["instruction_accuracy"] == 0.0
    tool_ref = '{"name":"refund_status","arguments":{"order_id":"A17"}}'
    exact = score_tool('refund_status(order_id="A17")', tool_ref)
    assert exact["ok"] is True
    assert exact["exact"] is True
    name_only = score_tool('{"name":"refund_status","arguments":{"order_id":"nope"}}', tool_ref)
    assert name_only["ok"] is False
    assert name_only["name_accuracy"] == 1.0
    row = {"reference": tool_ref, "checks": list(_INSTRUCT[1]["checks"])}
    assert (
        score_case("instruct", "ok", {"reference": _INSTRUCT[1]["reference"], "checks": row["checks"]})["ok"]
        is False
    )


def test_aggregate_episode_and_instruction() -> None:
    episode = get_library("episode")
    played = play_episode(_grid_row(), runner="oracle")
    metrics = aggregate_metrics(
        [{"id": "a", "latency_ms": 1.0, **played}],
        episode,
    )
    assert metrics["success_rate"] == 1.0
    assert metrics["mean_return"] == pytest.approx(played["episode_return"])
    assert metrics["invalid_action_rate"] == 0.0
    assert metrics["mean_survival_steps"] == played["survival_steps"]
    assert metrics["mean_levels_cleared"] == 2
    assert metrics["mean_score"] == 2
    assert metrics["mean_decision_latency_ms"] == 0.0
    assert metrics["p50_decision_latency_ms"] == 0.0
    assert metrics["p95_decision_latency_ms"] == 0.0
    assert metrics["crash_rate"] == 0.0
    assert metrics["legal_action_rate"] == 1.0
    assert metrics["mean_time_to_first_action_ms"] == 0.0
    assert metrics["mean_steps_per_second"] == 0.0
    constraint = get_library("constraint")
    scored = score_instruct(
        _INSTRUCT[1]["reference"], _INSTRUCT[1]["reference"], list(_INSTRUCT[1]["checks"])
    )
    packed = aggregate_metrics([{"id": "b", "latency_ms": 1.0, **scored}], constraint)
    assert packed["instruction_accuracy"] == 1.0


def _write_courier(root: Path) -> None:
    row = _grid_row()
    dest = root / "datasets" / "courier"
    dest.mkdir(parents=True)
    for split in ("train", "test", "gold"):
        record = {**row, "id": f"courier-{split}-0", "split": split}
        (dest / f"{split}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_pipeline_courier_oracle_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    config = tmp_path / "dataset-configs"
    config.mkdir()
    (config / "courier.yaml").write_text(
        "id: courier\nname: Courier\ntask: decide\nlocal_dir: courier\nlicense: lab-authored\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)
    _write_courier(tmp_path)
    oracle = run_pipeline(
        model_id="qwen3-8b", dataset_id="courier", split="gold", runner="oracle", root=tmp_path
    )
    baseline = run_pipeline(
        model_id="qwen3-8b", dataset_id="courier", split="gold", runner="baseline", root=tmp_path
    )
    assert oracle["status"] == "passed"
    assert oracle["metrics"]["success_rate"] == 1.0
    assert baseline["metrics"]["success_rate"] == 0.0
    assert baseline["status"] == "failed_kpi"


def test_pipeline_decision_courier_uses_choice_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    config = tmp_path / "dataset-configs"
    config.mkdir()
    (config / "courier.yaml").write_text(
        "id: courier\nname: Courier\ntask: decide\nlocal_dir: courier\nlicense: lab-authored\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)
    _write_courier(tmp_path)
    weights = tmp_path / "models" / "laya"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"x")
    seen: list[tuple[str, dict]] = []

    class Agent:
        def predict(self, state: str, questions: dict) -> dict:
            seen.append((state, questions))
            return {"answers": {"lab": {"choice": "east"}}, "completion_tokens": 1, "prompt_tokens": 8}

    monkeypatch.setattr("dgx_lab.pipeline._cached_laya", lambda *args, **kwargs: Agent())
    result = run_pipeline(
        model_id="laya",
        dataset_id="courier",
        split="gold",
        runner="decision",
        root=tmp_path,
    )
    assert result["metrics"]["runner"] == "decision"
    assert result["metrics"]["n"] == 1
    assert seen
    state, questions = seen[0]
    board = initial_state(_grid_row()["world"])
    facts, expected = choice_prompt(board)
    assert state == facts
    assert questions == expected
    assert "Rules:" in questions["lab"]["instructions"]
    assert "Reward:" in questions["lab"]["instructions"]
    assert questions["lab"]["instructions"] != state
    assert "east" in questions["lab"]["criteria"]


def test_preview_returns_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "dgx-lab"
    monkeypatch.setenv("DGX_LAB_ROOT", str(root))
    config = tmp_path / "dataset-configs"
    config.mkdir()
    (config / "courier.yaml").write_text(
        "id: courier\nname: Courier\ntask: decide\nlocal_dir: courier\nlicense: lab-authored\n",
        encoding="utf-8",
    )
    (config / "snake.yaml").write_text(
        "id: snake\nname: Snake\ntask: decide\nlocal_dir: snake\nlicense: lab-authored\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)
    _write_courier(root)
    snake = _snake_row()
    dest = root / "datasets" / "snake"
    dest.mkdir(parents=True)
    (dest / "gold.jsonl").write_text(json.dumps({**snake, "split": "gold"}) + "\n", encoding="utf-8")
    client = TestClient(create_app(serve_frontend=False))
    courier = client.get("/api/datasets/courier/preview", params={"split": "gold", "limit": 1})
    assert courier.status_code == 200
    assert courier.json()["rows"][0]["world"]["kind"] == "grid"
    snake_preview = client.get("/api/datasets/snake/preview", params={"split": "gold", "limit": 1})
    assert snake_preview.status_code == 200
    assert snake_preview.json()["rows"][0]["world"]["kind"] == "snake"
    monkeypatch.delenv("DGX_LAB_API_TOKEN", raising=False)
    blocked = client.post("/api/arenas/match", json={"model_id": "qwen3-8b"})
    assert blocked.status_code == 400
    logs = client.get("/api/arenas/logs")
    assert logs.status_code == 200
    assert logs.json()["logs"] == []
    models = client.get("/api/arenas/models")
    assert models.status_code == 200
    endpoint = [item for item in models.json()["models"] if item["engine"] == "vllm"]
    assert endpoint and all(not item["serving"] and item["readiness_reason"] for item in endpoint)


def test_parse_action_reads_the_direction_word() -> None:
    assert parse_action("east") == "east"
    assert parse_action("I choose west.") == "west"
    assert parse_action("south\n") == "south"
    assert parse_action("") == ""


def test_live_view_keeps_rules_off_the_user_turn() -> None:
    state = initial_state(_snake_row()["world"])
    brief = live_brief(state)
    view = live_view(state)
    assert "Rules:" not in brief
    assert "What each move does now" not in brief
    assert "east of the head" not in brief
    assert "Rules:" in view
    assert "Snake on" in brief
    assert brief in view


def test_open_ended_life_keeps_going_until_crash() -> None:
    row = _snake_row()
    world = open_ended_world(row["world"])
    played = play_episode({**row, "world": world}, runner="oracle")
    assert played["end_reason"] == "crash"
    assert played["score"] > 2
    assert played["ok"] is False
    state = initial_state(world)
    text = live_brief(state)
    assert "What each move does now" not in text
    assert "Steps remaining" not in text
    assert "Steps taken 0" in text


def test_life_metrics_include_return_and_legal_rate() -> None:
    played = play_episode(_grid_row(), runner="oracle")
    extras = _life_metrics(played)
    assert extras["episode_return"] == pytest.approx(played["episode_return"])
    assert extras["invalid_action_rate"] == 0.0
    assert extras["legal_action_rate"] == 1.0
    assert extras["tokens_per_second"] == 0.0
    assert extras["time_to_first_action_ms"] == 0.0
    crashed = play_episode(_snake_row(), runner="baseline")
    crash_metrics = _life_metrics(crashed)
    assert crash_metrics["legal_action_rate"] == pytest.approx(
        1.0 - crashed["invalid_actions"] / crashed["steps"]
    )


def test_snake_start_stays_off_the_border() -> None:
    rng = random.Random(1)
    for _ in range(12):
        _reference, world = _snake_world(rng)
        xs = [cell[0] for cell in world["snake"]]
        ys = [cell[1] for cell in world["snake"]]
        assert min(xs) >= 1
        assert max(xs) <= 6
        assert min(ys) >= 1
        assert world["campaign"] == 2
