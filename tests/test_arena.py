# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""The Snake arena: board, screen, adapters, match loop, log, and leaderboard."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dgx_lab import arena
from dgx_lab.api import create_app
from dgx_lab.arena import (
    append_arena_log,
    arena_brief,
    arena_leaderboard,
    list_arena_models,
    play_match,
    read_arena_logs,
    read_match_trace,
)
from dgx_lab.games.match import STARVE_AFTER, new_snake_world, run_match
from dgx_lab.games.observe import snake_observation, snake_screen
from dgx_lab.games.sim import initial_state, safe_snake_moves
from dgx_lab.paths import ensure_data_layout
from dgx_lab.players.base import Decision, MatchView, Player
from dgx_lab.players.chat import ChatPlayer, parse_move, play_decode, split_reasoning
from dgx_lab.players.choice import ChoicePlayer, label_to_move
from dgx_lab.players.control import ControlPlayer


class Scripted(Player):
    interface = "chat"

    def __init__(self, moves: list[str], *, error: str | None = None) -> None:
        self.id = "scripted"
        self._moves = list(moves)
        self._error = error

    def act(self, view: MatchView) -> Decision:
        move = self._moves.pop(0) if self._moves else view.state["direction"]
        return Decision(
            move=move, raw=f"Move: {move}", latency_ms=2.0, error=self._error if not move else None
        )


def test_new_world_is_random_with_free_pellets() -> None:
    boards = set()
    for seed in range(30):
        world = new_snake_world(random.Random(seed))
        state = initial_state(world)
        body = {tuple(cell) for cell in state["snake"]}
        food = tuple(state["food"])
        assert food not in body
        assert 1 <= food[0] <= state["width"] - 2
        assert 1 <= food[1] <= state["height"] - 2
        assert all(1 <= x <= state["width"] - 2 and 1 <= y <= state["height"] - 2 for x, y in body)
        assert state["max_steps"] is None
        boards.add((tuple(sorted(body)), food))
    assert len(boards) > 20


def test_pellets_respawn_on_free_cells_and_the_snake_grows() -> None:
    played = run_match(ControlPlayer("oracle"), seed=5)
    pellets = [frame["state"]["food"] for frame in played["trace"] if "pellet" in frame["events"]]
    assert played["summary"]["score"] >= 3
    assert played["summary"]["level"] == 1 + played["summary"]["score"] // 2
    assert played["summary"]["levels_cleared"] == played["summary"]["level"] - 1
    level_frames = [frame for frame in played["trace"] if "level" in frame["events"]]
    assert level_frames
    assert all(frame["level"] >= 2 for frame in level_frames)
    assert len(pellets) == played["summary"]["score"]
    for frame in played["trace"]:
        body = {tuple(cell) for cell in frame["state"]["snake"]}
        if "pellet" in frame["events"]:
            assert tuple(frame["state"]["food"]) not in body
    assert played["summary"]["length"] == 3 + played["summary"]["score"]


def test_screen_draws_the_map_heading_and_last_moves() -> None:
    state = initial_state(new_snake_world(random.Random(2)))
    history = [f"east: moved {n}" for n in range(8)]
    screen = snake_screen(state, history)
    rows = screen.split("\n\n")[0].split("\n")
    assert len(rows) == state["height"]
    assert rows[0] == "#" * state["width"]
    assert rows[-1] == "#" * state["width"]
    assert sum(row.count("H") for row in rows) == 1
    assert sum(row.count("O") for row in rows) == 1
    assert sum(row.count("o") for row in rows) == 2
    assert f"Heading: {state['direction']}" in screen
    assert "Score: 0" in screen
    assert "Length: 3" in screen
    assert "east: moved 7" in screen
    assert "east: moved 2" not in screen
    assert "Level" not in screen
    assert "Steps" not in screen


def test_structured_observation_has_explicit_coordinates_and_food_offset() -> None:
    state = {
        "width": 10,
        "height": 8,
        "snake": [[3, 4], [2, 4], [1, 4]],
        "direction": "east",
        "food": [7, 2],
        "score": 5,
        "level": 3,
    }
    observation = snake_observation(state)
    assert "Board: 10 columns x 8 rows" in observation
    assert "x increases east; y increases north" in observation
    assert "playable x=1..8, y=1..6" in observation
    assert "Body, head to tail: [(3,4), (2,4), (1,4)]" in observation
    assert "Food: (7,2); offset from head: dx=4, dy=-2" in observation
    assert "Immediate safe moves: east, north, south." in observation
    assert safe_snake_moves(state) == ["north", "south", "east"]


def test_split_reasoning_and_parse_move_survive_long_thinking() -> None:
    text = "<think>The pellet is north. I could say west first. Move: west would be wrong.</think>\nGo up.\nMove: north"
    thought, answer = split_reasoning(text)
    assert "pellet is north" in thought
    assert "<think>" not in answer
    assert parse_move(answer) == "north"
    assert parse_move("I will head east then north, so **Move: East**") == "east"
    assert parse_move("Move: south\nMove: west") == "west"
    assert parse_move("\\boxed{east}") == "east"
    assert parse_move("east") == "east"
    assert parse_move("Maybe north or south, hard to say") == ""
    assert parse_move("") == ""
    cut = "<think>still reasoning about north and east"
    thought, answer = split_reasoning(cut)
    assert answer == ""
    assert parse_move(answer) == ""
    assert "north" in thought


class FakeClient:
    def __init__(self, content: str | Exception, usage: dict[str, int] | None = None) -> None:
        self.content = content
        self.usage = usage or {"completion_tokens": 40, "prompt_tokens": 200}
        self.payloads: list[dict[str, Any]] = []

    def post(
        self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None
    ) -> Any:
        del url, headers
        self.payloads.append(json or {})
        content = self.content
        usage = self.usage

        class Response:
            def raise_for_status(self) -> None:
                if isinstance(content, Exception):
                    raise content

            def json(self) -> dict[str, Any]:
                return {"choices": [{"message": {"content": content}}], "usage": usage}

        return Response()


def _view() -> MatchView:
    state = initial_state(new_snake_world(random.Random(4)))
    return MatchView(
        state=state,
        rules="Snake rules.",
        screen=snake_screen(state, []),
        observation=snake_observation(state),
    )


def test_chat_player_sends_rules_and_screen_and_reads_the_move_line() -> None:
    client = FakeClient("<think>pellet is east</think>I turn.\nMove: east")
    decode = play_decode({"play": {"max_tokens": 2048, "temperature": 0.6, "thinking": False}})
    player = ChatPlayer(
        model_id="qwen3-8b",
        served="qwen3-8b",
        decode=decode,
        base_url="http://127.0.0.1:8000",
        token="t",
        client=client,  # type: ignore[arg-type]
    )
    view = _view()
    decision = player.act(view)
    assert decision.move == "east"
    assert decision.completion_tokens == 40
    assert "pellet is east" in decision.thought
    payload = client.payloads[0]
    assert payload["messages"][1]["content"] == view.observation
    assert "Snake rules." in payload["messages"][0]["content"]
    assert "x increasing east" in payload["messages"][0]["content"]
    assert payload["max_tokens"] == 2048
    assert payload["temperature"] == 0.6
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "stop" not in payload

    screen_client = FakeClient("east")
    screen_player = ChatPlayer(
        model_id="legacy",
        served="legacy",
        decode=play_decode({}),
        base_url="http://127.0.0.1:8000",
        token="t",
        observation_format="screen",
        client=screen_client,  # type: ignore[arg-type]
    )
    screen_player.act(view)
    assert screen_client.payloads[0]["messages"][1]["content"] == view.screen


def test_chat_player_default_decode_has_no_thinking_switch_and_no_stop() -> None:
    client = FakeClient("Move: north")
    player = ChatPlayer(
        model_id="m",
        served="m",
        decode=play_decode({}),
        base_url="http://127.0.0.1:8000",
        token="t",
        client=client,  # type: ignore[arg-type]
    )
    player.act(_view())
    assert "chat_template_kwargs" not in client.payloads[0]
    assert "stop" not in client.payloads[0]
    assert client.payloads[0]["max_tokens"] == 16
    assert client.payloads[0]["temperature"] == 0.0


def test_chat_player_logs_a_fault_instead_of_raising() -> None:
    import httpx

    player = ChatPlayer(
        model_id="m",
        served="m",
        decode=play_decode({}),
        base_url="http://127.0.0.1:8000",
        token="t",
        client=FakeClient(httpx.ConnectError("down")),  # type: ignore[arg-type]
    )
    decision = player.act(_view())
    assert decision.move == ""
    assert decision.error and "ConnectError" in decision.error
    lost = ChatPlayer(
        model_id="m",
        served="m",
        decode=play_decode({}),
        base_url="http://127.0.0.1:8000",
        token="t",
        client=FakeClient("I have no idea"),  # type: ignore[arg-type]
    ).act(_view())
    assert lost.move == ""
    assert lost.error == "no Move line in the reply"


def test_choice_player_uses_native_labels() -> None:
    seen: dict[str, Any] = {}

    class Agent:
        def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            seen["state"] = state
            seen["questions"] = questions
            return {"answers": {"lab": {"choice": "south (down)"}}, "completion_tokens": 1}

    view = _view()
    decision = ChoicePlayer(model_id="laya", agent=Agent()).act(view)
    assert decision.move == "south"
    assert seen["state"] == view.observation
    lab = seen["questions"]["lab"]
    assert list(lab["criteria"]) == ["north (up)", "south (down)", "east (right)", "west (left)"]
    assert "Snake rules." in lab["instructions"]
    assert "listed body runs head to tail" in lab["instructions"]
    assert label_to_move("east (right)") == "east"
    assert label_to_move("banana") == ""
    ChoicePlayer(model_id="laya-snake", agent=Agent(), observation_format="screen").act(view)
    assert seen["state"] == view.screen

    class Broken:
        def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("head fell over")

    fault = ChoicePlayer(model_id="laya", agent=Broken()).act(view)
    assert fault.move == "" and "RuntimeError" in (fault.error or "")


def test_straight_line_control_hits_a_wall_and_oracle_beats_it() -> None:
    floor = run_match(ControlPlayer("straight"), seed=9)["summary"]
    assert floor["end_reason"] == "wall"
    ceiling = run_match(ControlPlayer("oracle"), seed=9)["summary"]
    assert ceiling["score"] > floor["score"]
    assert ceiling["score"] >= 5


def test_unparsable_moves_keep_the_heading_and_are_counted() -> None:
    played = run_match(Scripted(["", "", ""], error="no Move line in the reply"), seed=1)
    summary = played["summary"]
    assert summary["unparsable_moves"] >= 3
    assert summary["faults"] >= 3
    assert summary["end_reason"] in {"wall", "body"}
    first = played["trace"][1]
    assert first["action"] is None
    assert first["valid"] is False
    head_before = played["trace"][0]["state"]["snake"][0]
    head_after = first["state"]["snake"][0]
    assert head_before != head_after
    assert summary["legal_action_rate"] < 1.0


def test_reversals_are_ignored_and_counted() -> None:
    world = new_snake_world(random.Random(3))
    heading = world["direction"]
    opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}[heading]
    played = run_match(Scripted([opposite]), seed=3)
    assert played["summary"]["reversal_attempts"] == 1
    assert played["trace"][1]["valid"] is False
    assert played["trace"][1]["state"]["direction"] == heading


def test_a_snake_that_never_finds_a_pellet_starves() -> None:
    reasons = []
    for seed in range(60):
        summary = run_match(ControlPlayer("straight"), seed=seed, starve_after=2)["summary"]
        reasons.append((summary["end_reason"], summary["steps"]))
    assert ("starved", 2) in reasons
    assert STARVE_AFTER == 500


def test_stop_ends_the_match_and_reports_stopped() -> None:
    frames: list[dict[str, Any]] = []
    played = run_match(
        ControlPlayer("oracle"),
        seed=5,
        on_frame=frames.append,
        stop=lambda: len([f for f in frames if f["action"]]) >= 4,
    )
    assert played["summary"]["end_reason"] == "stopped"
    assert played["summary"]["steps"] == 4


def test_summary_carries_latency_and_token_fields() -> None:
    played = run_match(Scripted(["east"]), seed=2)
    summary = played["summary"]
    assert summary["schema"] == 2
    assert summary["p50_decision_latency_ms"] == pytest.approx(2.0)
    assert summary["p95_decision_latency_ms"] == pytest.approx(2.0)
    assert summary["completion_tokens"] is None
    assert isinstance(summary["seed"], int)


def test_play_match_logs_a_row_and_a_replay_trace(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    record = play_match(model_id="control-straight", root=lab, seed=11)
    assert record["model_id"] == "control-straight"
    assert record["interface"] == "control"
    assert record["seed"] == 11
    logged = read_arena_logs(lab)
    assert logged[0]["match_id"] == record["match_id"]
    trace = read_match_trace(lab, record["match_id"])
    assert trace["match"]["match_id"] == record["match_id"]
    assert trace["frames"][0]["step"] == 0
    assert "raw" in trace["frames"][1]
    with pytest.raises(ValueError):
        read_match_trace(lab, "../escape")


def test_choice_model_plays_through_its_own_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = ensure_data_layout(tmp_path)

    class Agent:
        n = 0

        def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            Agent.n += 1
            assert "Heading:" in state
            return {
                "answers": {"lab": {"choice": "east (right)"}},
                "completion_tokens": 1,
                "prompt_tokens": 12,
            }

    monkeypatch.setattr(
        arena,
        "require_arena_model",
        lambda *args, **kwargs: {"id": "laya", "engine": "laya", "local_dir": "laya", "subfolder": ""},
    )
    monkeypatch.setattr(arena, "_cached_laya", lambda *args, **kwargs: Agent())
    record = play_match(model_id="laya", root=lab, seed=4, stop=lambda: Agent.n >= 3)
    assert record["interface"] == "choice"
    assert record["end_reason"] == "stopped"
    assert record["steps"] == 3
    assert record["completion_tokens"] == 3
    assert record["prompt_tokens"] == 36


def test_leaderboard_aggregates_per_model_and_ignores_old_rows(tmp_path: Path) -> None:
    lab = ensure_data_layout(tmp_path)
    append_arena_log({"model_id": "old", "score": 99, "end_reason": "crash"}, lab)

    def row(model: str, score: int, steps: int, unparsable: int) -> dict[str, Any]:
        return {
            "schema": 2,
            "match_id": f"{model}{score}",
            "model_id": model,
            "interface": "chat",
            "score": score,
            "legal_action_rate": 1.0 - unparsable / steps if steps else 0.0,
            "steps": steps,
            "unparsable_moves": unparsable,
            "p50_decision_latency_ms": 100.0,
            "p95_decision_latency_ms": 300.0,
        }

    for item in (row("a", 2, 20, 2), row("a", 6, 60, 0), row("b", 3, 10, 5)):
        append_arena_log(item, lab)
    board = arena_leaderboard(lab)["rows"]
    assert [item["model_id"] for item in board] == ["a", "b"]
    first = board[0]
    assert first["matches"] == 2
    assert first["best_score"] == 6
    assert first["mean_score"] == pytest.approx(4.0)
    assert first["best_level"] == 4
    assert first["mean_level"] == pytest.approx(3.0)
    assert first["mean_steps"] == pytest.approx(40.0)
    assert first["unparsable_rate"] == pytest.approx(2 / 80)
    assert first["p50_decision_latency_ms"] == pytest.approx(100.0)
    assert first["mean_legal_action_rate"] == pytest.approx(1 - 2 / 80)
    assert board[1]["unparsable_rate"] == pytest.approx(0.5)
    assert all(item["model_id"] != "old" for item in board)
    assert len(read_arena_logs(lab)) == 3


def test_list_arena_models_includes_served_decision_and_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "token")
    dest = tmp_path / "models" / "jev-9b"
    adapter = dest / "adapter_vllm"
    adapter.mkdir(parents=True)
    (dest / "model.safetensors").write_bytes(b"x")
    (adapter / "decision_head.json").write_text("{}", encoding="utf-8")
    (dest / "calibration.json").write_text("{}", encoding="utf-8")
    extra = tmp_path / "models" / "laya-bitext"
    extra.mkdir(parents=True)
    (extra / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr("dgx_lab.pipeline._served_ids", lambda *args, **kwargs: {"qwen3-8b"})
    listed = list_arena_models(root=tmp_path, token="token")
    by_id = {item["id"]: item for item in listed["models"]}
    assert by_id["qwen3-8b"]["interface"] == "chat"
    assert by_id["qwen3-8b"]["alignment"] == "hybrid"
    assert by_id["jev-9b"]["interface"] == "choice"
    assert by_id["laya-bitext"]["interface"] == "choice"
    assert by_id["deepseek-r1-qwen-7b"]["serving"] is False
    assert "not being served" in by_id["deepseek-r1-qwen-7b"]["readiness_reason"]
    assert {"control-oracle", "control-random", "control-straight"} <= set(by_id)
    assert all(by_id[key]["interface"] == "control" for key in by_id if key.startswith("control-"))


def test_arena_brief_tells_each_adapter_its_own_instructions() -> None:
    chat = arena_brief(model_id="control-oracle")
    assert chat["interface"] == "control"
    assert chat["game"] == "snake"
    assert "Heading:" in chat["board"]
    structured_base = arena_brief(model_id="laya")
    assert "Food:" in structured_base["observation"]
    fitted = arena_brief(model_id="laya-snake")
    assert fitted["observation"] == fitted["board"]
    default = arena_brief()
    assert default["interface"] == "chat"
    assert "exactly one lowercase word" in default["rules"]


def test_api_streams_a_control_match_and_serves_the_leaderboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    client = TestClient(create_app(serve_frontend=False))
    with client.stream("POST", "/api/arenas/match", json={"model_id": "control-straight"}) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]
    kinds = [event["type"] for event in events]
    assert kinds[0] == "step"
    assert kinds[-1] == "done"
    assert events[0]["step"]["step"] == 0
    assert "Heading:" in events[0]["step"]["board"]
    result = events[-1]["result"]
    assert result["schema"] == 2
    assert result["level"] == 1 + result["score"] // 2
    board = client.get("/api/arenas/leaderboard").json()["rows"]
    assert board[0]["model_id"] == "control-straight"
    trace = client.get(f"/api/arenas/matches/{result['match_id']}")
    assert trace.status_code == 200
    assert client.get("/api/arenas/matches/zzzz").status_code == 404
    bad = client.post("/api/arenas/match", json={"model_id": "control-nope"})
    assert bad.status_code == 400


def test_snake_fit_prompt_matches_what_the_choice_player_sends() -> None:
    from dgx_lab.snake_fit import collect_demonstrations, snake_prompt

    rows = collect_demonstrations(3, seed=7)
    assert len(rows) > 50
    assert {row["move"] for row in rows} <= {"north", "south", "east", "west"}
    seen: dict[str, Any] = {}

    class Agent:
        def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            seen["state"] = state
            seen["questions"] = questions
            return {"answers": {"lab": {"choice": "east (right)"}}}

    from dgx_lab.games.observe import snake_rules

    view = MatchView(state={}, rules=snake_rules(), screen=rows[0]["screen"])
    ChoicePlayer(model_id="laya", agent=Agent(), observation_format="screen").act(view)
    state, question = snake_prompt(rows[0]["screen"])
    lab = seen["questions"]["lab"]
    assert state == seen["state"]
    assert question["ins"] == lab["instructions"]
    assert list(question["crit"]) == list(lab["criteria"])

    state, question = snake_prompt(rows[0]["screen"], rows[0]["observation"], observation_format="structured")
    view = MatchView(
        state={}, rules=snake_rules(), screen=rows[0]["screen"], observation=rows[0]["observation"]
    )
    ChoicePlayer(model_id="laya", agent=Agent()).act(view)
    assert state == seen["state"] == rows[0]["observation"]
    assert question["ins"] == seen["questions"]["lab"]["instructions"]
    assert list(question["crit"]) == list(seen["questions"]["lab"]["criteria"])


def test_demonstrator_labels_a_safe_move_toward_the_pellet() -> None:
    from dgx_lab.snake_fit import Demonstrator

    rows: list[dict[str, Any]] = []
    played = run_match(Demonstrator(random.Random(1), rows, explore=0.0), seed=3)
    assert played["summary"]["score"] >= 3
    assert len(rows) == played["summary"]["steps"]


def test_snake_fit_reports_paired_episode_outcomes() -> None:
    from dgx_lab.snake_fit import evaluate_episodes

    class Agent:
        def predict(self, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            del state, questions
            return {"answers": {"lab": {"choice": "east (right)"}}}

    first = evaluate_episodes(Agent(), matches=4, seed=91, observation_format="structured")
    second = evaluate_episodes(Agent(), matches=4, seed=91, observation_format="structured")
    assert first == second
    assert first["matches"] == 4
    assert first["seed_start"] == 91
    assert 0.0 <= first["mean_legal_action_rate"] <= 1.0
    assert first["crash_rate"] == 1.0
