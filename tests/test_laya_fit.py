# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Choice targets and the calibration holdout. The GPU fit is not part of this check."""

from dgx_lab.laya_fit import fitted_config, holdout_indexes, one_hot


def test_one_hot_matches_the_reference_label() -> None:
    options = ["ACCOUNT", "ORDER", "REFUND"]
    assert one_hot(options, "ORDER") == [0.0, 1.0, 0.0]
    assert one_hot(options, "MISSING") is None


def test_holdout_stays_out_of_the_update_rows() -> None:
    calib, train = holdout_indexes(100, seed=1, calib_max=400)
    assert len(calib) == 10
    assert set(calib).isdisjoint(train)
    assert len(calib) + len(train) == 100
    again, _ = holdout_indexes(100, seed=1, calib_max=400)
    assert again == calib


def test_fitted_config_drops_inherited_option_buckets() -> None:
    cfg = {"temperature": [1.0, 1.2, 1.4], "temperature_by_options": {"choice:11+": 0.1}, "max_len": 512}
    written = fitted_config(cfg, [1.5, 1.2, 1.4], model_name="laya-bitext")
    assert "temperature_by_options" not in written
    assert written["temperature"] == [1.5, 1.2, 1.4]
    assert written["model_name"] == "laya-bitext"
    assert cfg["temperature_by_options"]["choice:11+"] == 0.1


def test_calibration_drops_prompts_seen_in_training() -> None:
    from dgx_lab.laya_fit import unseen_calibration

    train = [{"key": "a"}, {"key": "b"}]
    calib = [{"key": "a"}, {"key": "c"}, {"ids": [1]}]
    assert unseen_calibration(calib, train) == [{"key": "c"}, {"ids": [1]}]
