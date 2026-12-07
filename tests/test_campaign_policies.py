# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Campaign policies: one-word answers for the 2-goal / 2-pellet Pipeline."""

from __future__ import annotations

from dgx_lab.campaign_policies import (
    CHOICE_LEAD,
    ChatPolicy,
    ChoicePolicy,
    campaign_decode,
    choice_prompt,
)
from dgx_lab.episodes import (
    choice_facts,
    initial_state,
    live_brief,
    live_system,
    play_episode,
)


def _board() -> dict:
    return initial_state(
        {
            "kind": "grid",
            "width": 5,
            "height": 5,
            "start": [0, 0],
            "goal": [2, 0],
            "walls": [[0, 1]],
            "max_steps": 8,
        }
    )


def _snake() -> dict:
    return initial_state(
        {
            "kind": "snake",
            "width": 8,
            "height": 8,
            "snake": [[3, 3], [2, 3], [1, 3]],
            "direction": "east",
            "food": [3, 5],
            "max_steps": 16,
        }
    )


def test_campaign_decode_is_yaml_knobs_only() -> None:
    qwen = campaign_decode(
        {
            "engine": "vllm",
            "reasoning": True,
            "campaign": {"max_tokens": 8, "disable_thinking": True},
        }
    )
    assert qwen["max_tokens"] == 8
    assert qwen["disable_thinking"] is True
    assert qwen["strip_reasoning"] is True
    assert qwen["stop"] == ["\n"]
    r1 = campaign_decode(
        {
            "engine": "vllm",
            "reasoning": True,
            "campaign": {"max_tokens": 64, "strip_reasoning": True, "disable_thinking": False},
        }
    )
    assert r1["max_tokens"] == 64
    assert r1["disable_thinking"] is False
    assert r1["strip_reasoning"] is True
    assert r1["stop"] is None
    laya = campaign_decode({"engine": "laya", "campaign": {}})
    assert laya["max_tokens"] == 8


def test_choice_prompt_puts_rules_in_instructions() -> None:
    courier = _board()
    facts, questions = choice_prompt(courier)
    lab = questions["lab"]
    assert facts == choice_facts(courier)
    assert "Rules:" not in facts
    assert "Reward:" not in facts
    assert "east of you" not in facts
    assert "What each move does now" not in facts
    assert facts == live_brief(courier)
    assert "Rules:" in lab["instructions"]
    assert "Reward:" in lab["instructions"]
    assert CHOICE_LEAD in lab["instructions"]
    assert lab["criteria"] == {"north": "north", "south": "south", "east": "east", "west": "west"}
    assert facts != lab["instructions"]
    snake_facts, snake_q = choice_prompt(_snake())
    assert "Heading east" in snake_facts
    assert snake_q["lab"]["criteria"] == {"north": "north", "south": "south", "east": "east", "west": "west"}
    assert "crash" not in " ".join(snake_q["lab"]["criteria"].values())
    assert snake_facts != snake_q["lab"]["instructions"]


def test_choice_policy_sends_board_and_rules_apart() -> None:
    captured: dict[str, object] = {}

    class Agent:
        def predict(self, state: str, questions: dict) -> dict:
            captured["state"] = state
            captured["questions"] = questions
            return {"answers": {"lab": {"choice": "east"}}, "completion_tokens": 1, "prompt_tokens": 4}

    board = _board()
    text, _, tokens, prompt = ChoicePolicy(Agent()).act(board)
    assert text == "east"
    assert tokens == 1
    assert prompt == 4
    facts, questions = choice_prompt(board)
    assert captured["state"] == facts
    assert captured["questions"] == questions
    assert captured["state"] == live_brief(board)
    assert captured["state"] != questions["lab"]["instructions"]


def test_chat_policy_sends_rules_in_system() -> None:
    captured: dict[str, str] = {}

    def complete(system: str, brief: str) -> tuple[str, float, int | None, int | None]:
        captured["system"] = system
        captured["user"] = brief
        return "east", 1.0, 2, 10

    board = _board()
    text, latency, tokens, prompt = ChatPolicy(complete).act(board)
    assert text == "east"
    assert latency == 1.0
    assert tokens == 2
    assert prompt == 10
    assert captured["system"] == live_system(str(board["kind"]))
    assert "Rules:" in captured["system"]
    assert "Reward:" in captured["system"]
    assert "Rules:" not in captured["user"]
    assert captured["user"] == live_brief(board)


def test_play_episode_passes_board_and_records_brief() -> None:
    seen: list[dict] = []

    def act(state: dict) -> tuple[str, float, int | None, int | None]:
        seen.append(state)
        return "east", 1.0, 1, 8

    row = {
        "id": "courier-gold-0",
        "task": "decide",
        "reference": "east, east",
        "world": {
            "kind": "grid",
            "width": 5,
            "height": 5,
            "start": [0, 0],
            "goal": [2, 0],
            "walls": [[0, 1]],
            "max_steps": 8,
        },
        "messages": [{"role": "user", "content": "Reach the goal."}],
    }
    played = play_episode(row, runner="endpoint", act=act)
    assert seen
    assert isinstance(seen[0], dict)
    assert seen[0]["kind"] == "grid"
    opening = played["transcript"][0]["observation"]
    assert "Rules:" in opening
    for frame in played["transcript"][1:]:
        observation = frame["observation"]
        assert "Rules:" not in observation
        assert "What each move does now" not in observation
        assert observation == frame["board"]


def test_play_episode_chat_policy_keeps_system_plus_brief() -> None:
    captured: list[tuple[str, str]] = []

    def complete(system: str, brief: str) -> tuple[str, float, int | None, int | None]:
        captured.append((system, brief))
        return "east", 1.0, 1, 8

    row = {
        "id": "courier-gold-0",
        "task": "decide",
        "reference": "east, east",
        "world": {
            "kind": "grid",
            "width": 5,
            "height": 5,
            "start": [0, 0],
            "goal": [2, 0],
            "walls": [[0, 1]],
            "max_steps": 8,
        },
        "messages": [{"role": "user", "content": "Reach the goal."}],
    }
    play_episode(row, runner="endpoint", act=ChatPolicy(complete).act)
    assert captured
    assert captured[0][0] == live_system("grid")
    assert captured[0][1] == live_brief(_board())
