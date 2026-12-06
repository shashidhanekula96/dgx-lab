# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Large-set split math and probability scoring. No network."""

from __future__ import annotations

from dgx_lab.large_corpus import (
    TOTAL_ROWS,
    bitext_bounds,
    bitext_category_record,
    compact_ticket,
    format_csat,
    reservoir_sample,
    shuffled,
    split_bounds,
    squad_answer,
    support_row_to_record,
)
from dgx_lab.libraries import get_library
from dgx_lab.scoring import aggregate_metrics, score_pair


def test_shuffle_and_reservoir_are_stable() -> None:
    rows = list(range(50))
    assert shuffled(rows) == shuffled(rows)
    assert shuffled(rows) != rows
    sample = reservoir_sample(rows, 20)
    assert sample == reservoir_sample(rows, 20)
    assert len(sample) == 20
    assert any(item >= 20 for item in sample)


def test_split_seed_mixes_class_blocks_into_gold() -> None:
    blocked = [index // 10_000 for index in range(100_000)]
    gold = shuffled(blocked)[90_000:]
    assert set(gold) == set(range(10))


def test_split_is_eighty_ten_ten() -> None:
    bounds = split_bounds(TOTAL_ROWS)
    assert bounds["train"] == (0, 80_000)
    assert bounds["test"] == (80_000, 90_000)
    assert bounds["gold"] == (90_000, 100_000)
    covered = [stop - start for start, stop in bounds.values()]
    assert sum(covered) == 100_000


def test_ticket_compact_and_sentiment_record() -> None:
    raw = {
        "sentiment": "positive",
        "category": "onboarding",
        "intent": "initial_setup",
        "csat": 4,
        "conversation": [
            {"role": "user", "text": "I cannot sign in."},
            {"role": "agent", "text": "Resetting it."},
        ],
    }
    ticket = compact_ticket(raw)
    assert ticket is not None
    assert "Resetting" not in ticket["text"]
    record = support_row_to_record(
        "support-sentiment",
        "categorize",
        ticket,
        "gold",
        0,
        labels=["negative", "positive"],
    )
    assert record["reference"] == "positive"
    assert record["id"] == "support-sentiment-gold-0"
    assert "positive" in record["messages"][0]["content"]
    assert format_csat(4) == "0.800"


def test_squad_unanswerable() -> None:
    assert squad_answer({"text": [], "answer_start": []}) == "unanswerable"
    assert squad_answer({"text": ["Paris"], "answer_start": [0]}) == "Paris"


def test_probability_oracle_brier_is_zero() -> None:
    scored = score_pair("probability", "0.800", "0.800")
    assert scored["ok"] is True
    assert scored["brier"] == 0.0
    cases = []
    for index, prediction in enumerate(("0.800", "0.200")):
        reference = prediction
        case = {
            "id": str(index),
            "prompt": "p",
            "reference": reference,
            "prediction": prediction,
            "latency_ms": 1.0,
            **score_pair("probability", prediction, reference),
        }
        cases.append(case)
    metrics = aggregate_metrics(cases, get_library("probability"))
    assert metrics["one_minus_brier"] == 1.0
    assert metrics["brier"] == 0.0
    assert metrics["interval"]["low"] == 1.0


def test_bitext_gold_is_ten_thousand_marketplace_rows() -> None:
    bounds = bitext_bounds(26_872)
    assert bounds["gold"] == (16_872, 26_872)
    assert bounds["test"] == (11_872, 16_872)
    assert bounds["train"] == (0, 11_872)
    labels = ["ACCOUNT", "ORDER"]
    record = bitext_category_record(
        {"category": "ORDER", "instruction": "I want to cancel my order."},
        "gold",
        0,
        labels,
    )
    prompt = record["messages"][0]["content"]
    assert record["reference"] == "ORDER"
    assert "exactly one label from: ACCOUNT, ORDER." in prompt
    assert "I want to cancel my order." in prompt


def test_bitext_drops_eval_prompts_seen_in_train() -> None:
    from dgx_lab.large_corpus import drop_train_overlap

    def record(split: str, index: int, text: str) -> dict[str, object]:
        return {"id": f"{split}-{index}", "messages": [{"role": "user", "content": text}]}

    by_split = {
        "train": [record("train", 0, "Where is my invoice?")],
        "test": [record("test", 0, "where is  my INVOICE?"), record("test", 1, "Cancel my order")],
        "gold": [record("gold", 0, "Cancel my order"), record("gold", 1, "Where is my invoice?")],
    }
    dropped = drop_train_overlap(by_split)
    assert dropped == {"test": 1, "gold": 1}
    assert [r["id"] for r in by_split["test"]] == ["test-1"]
    assert [r["id"] for r in by_split["gold"]] == ["gold-0"]
