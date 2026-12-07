# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Live model × dataset smoke matrix; one pytest case per configured pair."""

from __future__ import annotations

import os

import pytest

from dgx_lab.pipeline import run_pipeline

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("DGX_LAB_LIVE") != "1",
        reason="set DGX_LAB_LIVE=1 to run model × dataset evaluations",
    ),
]


def test_model_dataset_pair(
    model_id: str,
    dataset_id: str,
    split: str,
    limit: int | None,
    decision_adapter: str,
    record_property,
) -> None:
    result = run_pipeline(
        model_id=model_id,
        dataset_id=dataset_id,
        split=split,
        limit=limit,
        decision_adapter=decision_adapter,
    )
    metrics = result["metrics"]
    record_property("run_id", result["run_id"])
    record_property("model_id", model_id)
    record_property("dataset_id", dataset_id)
    record_property("score", metrics.get("success_rate"))
    record_property("runner", metrics.get("runner"))
    record_property("decision_adapter", metrics.get("decision_adapter"))
    assert metrics["n"] > 0
