# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Deterministic behavioral checks for Snake policies and their reference controls."""

from __future__ import annotations

import statistics

from dgx_lab.games.match import run_match
from dgx_lab.players.control import ControlPlayer, safe_moves


def test_pathfinder_beats_floor_controls_over_paired_seed_set() -> None:
    seeds = range(32)
    oracle = [run_match(ControlPlayer("oracle"), seed=seed)["summary"] for seed in seeds]
    random_rows = [run_match(ControlPlayer("random", seed=seed), seed=seed)["summary"] for seed in seeds]
    straight = [run_match(ControlPlayer("straight"), seed=seed)["summary"] for seed in seeds]

    oracle_mean = statistics.fmean(row["score"] for row in oracle)
    random_mean = statistics.fmean(row["score"] for row in random_rows)
    straight_mean = statistics.fmean(row["score"] for row in straight)
    assert oracle_mean >= 17
    assert oracle_mean >= random_mean + 15
    assert oracle_mean >= straight_mean + 15
    assert all(row["end_reason"] in {"wall", "body", "won"} for row in oracle)


def test_pathfinder_picks_an_immediately_safe_action_when_one_exists() -> None:
    for seed in range(12):
        played = run_match(ControlPlayer("oracle"), seed=seed)
        prior_state = played["trace"][0]["state"]
        for frame in (item for item in played["trace"] if item.get("action")):
            options = safe_moves(prior_state)
            if options:
                assert frame["action"] in options
            else:
                assert frame["action"] == prior_state["direction"]
            prior_state = frame["state"]


def test_control_match_replays_are_deterministic_for_fixed_seed() -> None:
    first = run_match(ControlPlayer("oracle"), seed=41)
    second = run_match(ControlPlayer("oracle"), seed=41)
    assert first["summary"] == second["summary"]
    assert [frame["state"] for frame in first["trace"]] == [frame["state"] for frame in second["trace"]]
    assert [frame["action"] for frame in first["trace"]] == [frame["action"] for frame in second["trace"]]
