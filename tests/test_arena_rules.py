# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Arena: editable rules, per-model play settings, seeds, series, history, and the grouped leaderboard."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from dgx_lab.api import create_app
from dgx_lab.arena import (
    append_arena_log,
    arena_brief,
    arena_leaderboard,
    arena_rules,
    list_matches,
    play_match,
    play_settings,
    read_match_trace,
    reset_arena_rules,
    save_arena_rules,
    series_summary,
    settings_label,
    update_play_settings,
)
from dgx_lab.audit import read_audit
from dgx_lab.games.observe import SNAKE_STRUCTURED_RULES, rules_sha
from dgx_lab.paths import ensure_data_layout

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lab"
    monkeypatch.setenv("DGX_LAB_ROOT", str(root))
    return ensure_data_layout(root)


def _events(response: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in response.iter_lines() if line]


def test_edited_rules_reach_the_brief_and_the_match_log_and_reset_restores_them(lab: Path) -> None:
    default = arena_rules(root=lab)
    assert default["edited"] is False
    assert default["rules"] == default["default"] == SNAKE_STRUCTURED_RULES
    assert default["sha"] == rules_sha(SNAKE_STRUCTURED_RULES)

    saved = save_arena_rules("  Eat pellets. Avoid walls. Never reverse.  ", root=lab)
    assert saved["edited"] is True
    assert saved["rules"] == "Eat pellets. Avoid walls. Never reverse."
    assert saved["default"] == SNAKE_STRUCTURED_RULES
    assert saved["sha"] == rules_sha(saved["rules"])
    stored = json.loads((lab / "arena" / "rules.json").read_text(encoding="utf-8"))
    assert stored["sha"] == saved["sha"]

    brief = arena_brief(model_id="laya", root=lab)
    assert brief["rules"].startswith("Eat pellets. Avoid walls. Never reverse.")
    assert "Pick your next move" in brief["rules"]
    chat = arena_brief(root=lab)
    assert chat["rules"].startswith("Eat pellets.")
    assert "exactly one lowercase word" in chat["rules"]
    assert "Scripted" in arena_brief(model_id="control-oracle", root=lab)["rules"]

    record = play_match(model_id="control-straight", root=lab, seed=3)
    assert record["rules_sha"] == saved["sha"]
    assert record["rules_edited"] is True
    assert record["settings_label"] == "scripted"

    restored = reset_arena_rules(root=lab)
    assert restored["edited"] is False
    assert restored["rules"] == SNAKE_STRUCTURED_RULES
    assert not (lab / "arena" / "rules.json").exists()
    again = play_match(model_id="control-straight", root=lab, seed=3)
    assert again["rules_edited"] is False
    assert again["rules_sha"] != saved["sha"]
    controls = [row for row in arena_leaderboard(lab)["rows"] if row["model_id"] == "control-straight"]
    assert len(controls) == 1 and controls[0]["matches"] == 2 and controls[0]["rules_sha"] is None
    actions = [entry["details"] for entry in read_audit(lab) if entry["action"] == "arena.rules"]
    assert any(item.get("reset") for item in actions)


def test_rules_api_validates_and_reports_the_model_default(lab: Path) -> None:
    client = TestClient(create_app(serve_frontend=False))
    assert client.put("/api/arenas/rules", json={"rules": "   "}).status_code == 400
    assert client.put("/api/arenas/rules", json={"rules": "x" * 4001}).status_code == 400
    ok = client.put("/api/arenas/rules", json={"rules": "y" * 4000})
    assert ok.status_code == 200
    body = ok.json()
    assert set(body) >= {"game", "rules", "default", "edited", "sha"}
    assert body["edited"] is True
    screen = client.get("/api/arenas/rules", params={"model_id": "laya-snake"}).json()
    assert screen["rules"] == "y" * 4000
    assert "H is your head" in screen["default"]
    reset = client.delete("/api/arenas/rules").json()
    assert reset["edited"] is False
    assert client.get("/api/arenas/rules").json()["rules"] == SNAKE_STRUCTURED_RULES


def _config_root(tmp_path: Path) -> Path:
    config = tmp_path / "config"
    models = config / "configs" / "models"
    models.mkdir(parents=True)
    for name in ("qwen3-8b", "laya"):
        shutil.copy(REPO / "configs" / "models" / f"{name}.yaml", models / f"{name}.yaml")
    return config


def test_play_settings_round_trip_validate_and_audit(lab: Path, tmp_path: Path) -> None:
    config = _config_root(tmp_path)
    current = play_settings("qwen3-8b", root=lab, config_root=config)
    assert current["interface"] == "chat"
    assert current["play"]["max_tokens"] == 16
    assert current["settings_label"] == "thinking off · temp 0 · 16 tokens"

    saved = update_play_settings(
        "qwen3-8b",
        {"thinking": True, "temperature": 0.6, "max_tokens": 1024, "observation_format": "screen"},
        root=lab,
        config_root=config,
    )
    assert saved["play"] == {
        "observation_format": "screen",
        "thinking": True,
        "temperature": 0.6,
        "max_tokens": 1024,
    }
    assert saved["settings_label"] == "thinking on · temp 0.6 · 1024 tokens · screen view"
    raw = yaml.safe_load((config / "configs" / "models" / "qwen3-8b.yaml").read_text(encoding="utf-8"))
    assert raw["play"]["max_tokens"] == 1024
    assert raw["serve"]  # the rest of the card is kept
    assert raw["id"] == "qwen3-8b"

    cleared = update_play_settings("qwen3-8b", {"thinking": None}, root=lab, config_root=config)
    assert cleared["play"]["thinking"] is None
    assert cleared["settings_label"].startswith("thinking default")

    for bad in (
        {"temperature": 2.5},
        {"temperature": True},
        {"max_tokens": 0},
        {"max_tokens": 4096},
        {"max_tokens": 1.5},
        {"thinking": "yes"},
        {"observation_format": "pixels"},
        {"top_k": 3},
    ):
        with pytest.raises(ValueError):
            update_play_settings("qwen3-8b", bad, root=lab, config_root=config)
    with pytest.raises(ValueError):
        update_play_settings("laya", {"temperature": 0.2}, root=lab, config_root=config)
    choice = update_play_settings("laya", {"observation_format": "screen"}, root=lab, config_root=config)
    assert choice["fields"] == ["observation_format"]
    assert choice["settings_label"] == "screen view"
    with pytest.raises(ValueError):
        update_play_settings("control-oracle", {"thinking": True}, root=lab)

    entries = [entry for entry in read_audit(lab) if entry["action"] == "arena.play"]
    assert len(entries) == 3
    assert entries[-1]["details"]["model_id"] == "qwen3-8b"
    assert entries[-1]["details"]["after"]["max_tokens"] == 1024


def test_play_settings_api_rejects_controls(lab: Path) -> None:
    client = TestClient(create_app(serve_frontend=False))
    got = client.get("/api/arenas/models/control-oracle/play")
    assert got.status_code == 200
    assert got.json()["fields"] == []
    assert client.put("/api/arenas/models/control-oracle/play", json={"thinking": True}).status_code == 400
    assert client.get("/api/arenas/models/no-such-model/play").status_code == 404


def test_same_seed_gives_the_same_trace(lab: Path) -> None:
    def moves(record: dict[str, Any]) -> list[Any]:
        frames = read_match_trace(lab, record["match_id"])["frames"]
        return [(frame["action"], frame["state"]["snake"], frame["state"]["food"]) for frame in frames]

    for control in ("control-oracle", "control-random"):
        first = play_match(model_id=control, root=lab, seed=1234)
        second = play_match(model_id=control, root=lab, seed=1234)
        assert first["seed"] == second["seed"] == 1234
        assert moves(first) == moves(second)
        assert first["score"] == second["score"]
    other = play_match(model_id="control-random", root=lab, seed=99)
    assert moves(other) != moves(first)


def test_series_streams_matches_with_consecutive_seeds_and_an_aggregate(lab: Path) -> None:
    client = TestClient(create_app(serve_frontend=False))
    with client.stream(
        "POST", "/api/arenas/series", json={"model_id": "control-oracle", "count": 3, "seed": 40}
    ) as response:
        assert response.status_code == 200
        events = _events(response)
    starts = [event for event in events if event["type"] == "match_start"]
    assert [event["seed"] for event in starts] == [40, 41, 42]
    steps = [event for event in events if event["type"] == "step"]
    assert steps and steps[0]["step"]["step"] == 0 and steps[0]["index"] == 0
    done = [event["result"] for event in events if event["type"] == "match_done"]
    assert [item["seed"] for item in done] == [40, 41, 42]
    assert len({item["series_id"] for item in done}) == 1
    final = events[-1]
    assert final["type"] == "series_done"
    summary = final["summary"]
    scores = [item["score"] for item in done]
    assert summary["matches"] == 3
    assert summary["scores"] == scores
    assert summary["best_score"] == max(scores)
    assert summary["worst_score"] == min(scores)
    assert summary["mean_score"] == pytest.approx(sum(scores) / 3)
    assert summary["mean_survival_steps"] == pytest.approx(sum(item["steps"] for item in done) / 3)
    assert 0.0 <= summary["invalid_move_rate"] <= 1.0
    assert summary["seed"] == 40

    history = client.get("/api/arenas/matches", params={"model_id": "control-oracle", "limit": 2}).json()[
        "matches"
    ]
    assert [row["match_id"] for row in history] == [done[2]["match_id"], done[1]["match_id"]]
    assert all(row["settings_label"] == "scripted" for row in history)
    assert client.get("/api/arenas/matches", params={"model_id": "control-random"}).json()["matches"] == []

    assert (
        client.post("/api/arenas/series", json={"model_id": "control-oracle", "count": 21}).status_code == 422
    )
    assert client.post("/api/arenas/series", json={"model_id": "control-nope", "count": 2}).status_code == 400

    with client.stream(
        "POST", "/api/arenas/match", json={"model_id": "control-oracle", "seed": 40}
    ) as response:
        single = _events(response)[-1]["result"]
    assert single["seed"] == 40
    assert single["score"] == done[0]["score"]


def test_series_summary_counts_reversals_and_unparsable_moves_as_invalid() -> None:
    rows = [
        {
            "score": 2,
            "steps": 10,
            "survival_steps": 10,
            "unparsable_moves": 1,
            "reversal_attempts": 1,
            "mean_decision_latency_ms": 100.0,
            "seed": 1,
        },
        {
            "score": 4,
            "steps": 30,
            "survival_steps": 30,
            "unparsable_moves": 0,
            "reversal_attempts": 0,
            "mean_decision_latency_ms": 300.0,
            "seed": 2,
        },
    ]
    summary = series_summary(rows, seed=1)
    assert summary["invalid_move_rate"] == pytest.approx(2 / 40)
    assert summary["mean_decision_latency_ms"] == pytest.approx(200.0)
    assert summary["mean_survival_steps"] == pytest.approx(20.0)
    assert series_summary([])["matches"] == 0


def test_leaderboard_separates_rule_variants(lab: Path) -> None:
    def row(model: str, score: int, sha: str | None, edited: bool = False) -> dict[str, Any]:
        return {
            "schema": 2,
            "match_id": f"{model}{score}{sha}",
            "model_id": model,
            "interface": "chat",
            "score": score,
            "steps": 20,
            "survival_steps": 20,
            "unparsable_moves": 1,
            "reversal_attempts": 1,
            "legal_action_rate": 0.9,
            "mean_decision_latency_ms": 50.0,
            "rules_sha": sha,
            "rules_edited": edited,
            "settings_label": "thinking off · temp 0 · 16 tokens",
        }

    for item in (row("a", 2, "aaa"), row("a", 4, "aaa"), row("a", 8, "bbb", True), row("a", 1, None)):
        append_arena_log(item, lab)
    board = arena_leaderboard(lab)["rows"]
    assert [(item["model_id"], item["rules_sha"]) for item in board] == [
        ("a", "bbb"),
        ("a", "aaa"),
        ("a", None),
    ]
    edited, default, old = board
    assert edited["rules_edited"] is True and default["rules_edited"] is False
    assert default["matches"] == 2
    assert default["mean_score"] == pytest.approx(3.0)
    assert default["best_score"] == 4
    assert default["mean_survival_steps"] == pytest.approx(20.0)
    assert default["mean_decision_latency_ms"] == pytest.approx(50.0)
    assert default["invalid_move_rate"] == pytest.approx(4 / 40)
    assert default["best_level"] == 3
    assert default["settings_labels"] == ["thinking off · temp 0 · 16 tokens"]
    assert old["matches"] == 1
    assert len(list_matches(lab, model_id="a")) == 4


def test_settings_label_formats() -> None:
    assert settings_label({"interface": "control"}) == "scripted"
    assert settings_label({"interface": "choice", "observation_format": "structured"}) == "structured view"
    assert (
        settings_label({"interface": "chat", "thinking": False, "temperature": 0.0, "max_tokens": 16})
        == "thinking off · temp 0 · 16 tokens"
    )


def test_laya_fitting_ignores_edited_arena_rules(tmp_path, monkeypatch) -> None:
    from dgx_lab import snake_fit
    from dgx_lab.arena import save_arena_rules
    from dgx_lab.games.observe import default_snake_rules, snake_rules

    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    save_arena_rules("Experiment: always go north.", root=tmp_path)
    assert snake_rules(root=tmp_path) == "Experiment: always go north."
    source = open(snake_fit.__file__, encoding="utf-8").read()
    assert "snake_rules()" not in source.replace("default_snake_rules()", "")
    assert default_snake_rules() != "Experiment: always go north."


def test_null_clears_a_saved_play_setting_and_stopped_matches_are_not_logged(tmp_path, monkeypatch) -> None:
    from dgx_lab.arena import play_match, read_arena_logs

    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    stopped = play_match(model_id="control-random", root=tmp_path, seed=3, stop=lambda: True)
    assert stopped["end_reason"] == "stopped" and stopped["logged"] is False
    assert read_arena_logs(tmp_path) == []
    finished = play_match(model_id="control-random", root=tmp_path, seed=3)
    assert finished["end_reason"] != "stopped" and "logged" not in finished
    assert [row["match_id"] for row in read_arena_logs(tmp_path)] == [finished["match_id"]]
