# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Generated RLCD score sets for JEV and Laya."""

from __future__ import annotations

import json
from pathlib import Path

from dgx_lab.catalog import list_datasets
from dgx_lab.rlcd_corpus import SPLITS, build_rows, write_splits


def test_large_rlcd_splits_are_disjoint_and_sized(tmp_path: Path) -> None:
    dest = tmp_path / "rlcd-choice-large"
    counts = write_splits("rlcd-choice-large", dest)
    assert counts == SPLITS
    ids: set[str] = set()
    texts: set[str] = set()
    for name in SPLITS:
        lines = (dest / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == SPLITS[name]
        for line in lines:
            row = json.loads(line)
            assert row["id"] not in ids
            ids.add(row["id"])
            prompt = row["messages"][0]["content"]
            assert prompt not in texts
            texts.add(prompt)
            assert row["reference"] in {"World", "Sports", "Business", "Sci/Tech"}


def test_noul_large_is_binary_probability(tmp_path: Path) -> None:
    rows = build_rows("rlcd-noul-large")
    gold = rows["gold"]
    assert len(gold) == 100
    assert {row["reference"] for row in gold} == {"0.000", "1.000"}
    assert all(row["task"] == "probability" for row in gold)


def test_catalog_materialize_writes_large_sets(tmp_path: Path) -> None:
    rows = {item["id"]: item for item in list_datasets(lab_root=tmp_path)}
    for ident in ("rlcd-choice-large", "rlcd-noul-large", "rlcd-sentiment-large"):
        assert rows[ident]["ready"] is True
        assert rows[ident]["splits"]["gold"] == 100
        assert rows[ident]["splits"]["train"] == 800
