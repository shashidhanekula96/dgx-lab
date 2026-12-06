# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
from collections import Counter

from dgx_lab.training.data import _sample_training_rows


def rows(counts):
    return [
        {"id": f"{label}-{index}", "reference": label}
        for label, count in counts.items()
        for index in range(count)
    ]


def test_proportional_sampling_is_seeded_and_preserves_source_shares():
    source = rows({"common": 8, "rare": 2, "singleton": 1})
    first, counts = _sample_training_rows(source, limit=7, mode="proportional", task="categorize", seed=42)
    second, _ = _sample_training_rows(source, limit=7, mode="proportional", task="categorize", seed=42)

    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert len(first) == 7
    assert counts == {"common": 5, "rare": 1, "singleton": 1}


def test_balanced_sampling_caps_to_available_rare_rows_without_replacement():
    source = rows({"common": 8, "rare": 2, "singleton": 1})
    first, counts = _sample_training_rows(source, limit=5, mode="balanced", task="categorize", seed=7)
    second, _ = _sample_training_rows(source, limit=5, mode="balanced", task="categorize", seed=7)

    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert counts == {"common": 2, "rare": 2, "singleton": 1}
    assert len({row["id"] for row in first}) == len(first)


def test_balanced_without_limit_uses_smallest_class_size():
    selected, counts = _sample_training_rows(
        rows({"a": 9, "b": 4, "c": 2}), limit=None, mode="balanced", task="route", seed=1
    )
    assert len(selected) == 6
    assert counts == {"a": 2, "b": 2, "c": 2}


def test_requested_limit_above_available_keeps_every_row():
    source = rows({"a": 3, "b": 1})
    selected, counts = _sample_training_rows(source, limit=50, mode="balanced", task="categorize", seed=1)
    assert Counter(row["reference"] for row in selected) == Counter({"a": 3, "b": 1})
    assert counts == {"a": 3, "b": 1}
