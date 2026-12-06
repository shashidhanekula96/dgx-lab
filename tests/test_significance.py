# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Paired bootstrap and McNemar."""

from __future__ import annotations

from pathlib import Path

import pytest
from compare_helpers import make_run

from dgx_lab.significance import compare_significance, mcnemar, paired_bootstrap


def _cases(flags: list[bool]) -> list[dict]:
    return [
        {"id": f"c{i}", "ok": flag, "exact": flag, "f1": 1.0 if flag else 0.0} for i, flag in enumerate(flags)
    ]


def test_identical_runs() -> None:
    cases = _cases([True, False] * 20)
    result = paired_bootstrap(cases, cases, "exact_match")
    assert result["delta"] == 0 and result["p_value"] == pytest.approx(1.0)
    assert result["n_paired"] == 40
    assert mcnemar(cases, cases)["p_value"] == 1.0


def test_clearly_better() -> None:
    good = _cases([True] * 90 + [False] * 10)
    bad = _cases([True] * 50 + [False] * 50)
    result = paired_bootstrap(good, bad, "mean_f1")
    assert result["delta"] == pytest.approx(0.4)
    assert result["ci_low"] > 0 and result["p_value"] < 0.01
    assert mcnemar(good, bad)["p_value"] < 0.001


def test_aligns_on_id() -> None:
    a = _cases([True, True, True])
    b = list(reversed(_cases([True, True, False])))
    assert paired_bootstrap(a, b, "success_rate")["n_paired"] == 3
    assert paired_bootstrap(a, [], "success_rate")["delta"] is None


def test_mcnemar_known_counts() -> None:
    a = _cases([True] * 8 + [False] * 2)
    b = _cases([False] * 8 + [True] * 2)
    small = mcnemar(a, b)
    assert (small["a_only"], small["b_only"], small["method"]) == (8, 2, "exact")
    assert small["p_value"] == pytest.approx(2 * (1 + 10 + 45) / 1024)
    big = mcnemar(_cases([True] * 40 + [False] * 10), _cases([False] * 40 + [True] * 10))
    assert big["method"] == "chi2"
    assert big["p_value"] == pytest.approx(4.11e-5, rel=0.01)


def test_compare_significance_from_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DGX_LAB_ROOT", str(tmp_path))
    a = make_run(tmp_path, "m1", "ds", 0.9, cases=_cases([True] * 90 + [False] * 10))
    b = make_run(tmp_path, "m2", "ds", 0.5, cases=_cases([True] * 50 + [False] * 50))
    result = compare_significance(a, b, tmp_path)
    assert result["metric"] == "exact_match" and not result["tie"]
    assert result["mcnemar"]["a_only"] == 40
