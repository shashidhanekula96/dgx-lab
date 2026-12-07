# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Training data recipe: every fix with exact counts, their order, the data report, extra datasets, issues and routes."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pipeline_helpers import make_dataset
from training_helpers import RAW, make_lab, read_split, rewrite_split

from dgx_lab.checks import prompt_key
from dgx_lab.corpus import load_split
from dgx_lab.training.config import config_sha, validate_config
from dgx_lab.training.data import (
    build_training_rows,
    load_training_rows,
    row_label,
    row_prompt,
    split_rows,
)
from dgx_lab.training.recipe import apply_recipe, find_issues, near_key

LAYA = {"engine": "laya", "params_b": 0.42}


def row(prompt: str, label: str = "a", **extra: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": prompt}], "reference": label, **extra}


def apply(
    rows: list[dict[str, Any]],
    role: str = "train",
    task: str = "categorize",
    max_len: int = 64,
    eval_keys: set[str] | None = None,
    seed: int = 1,
    **recipe: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return apply_recipe(
        rows, recipe, task=task, max_len=max_len, eval_keys=eval_keys or set(), role=role, seed=seed
    )


def word(i: int) -> str:
    """A digit-free token per number, so near-duplicate grouping (which masks digits) keeps these rows apart."""
    return "".join(chr(97 + int(d)) for d in str(i))


def config(**data: Any) -> dict[str, Any]:
    return validate_config({**RAW, "data": data}, LAYA)


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_lab(tmp_path, monkeypatch)


# -- single fixes -------------------------------------------------------------------------------------------------


def test_near_key_ignores_case_spacing_digits_and_placeholders() -> None:
    assert near_key("Where is  ORDER 12345?") == near_key("where is order 7?") == "where is order 0?"
    assert (
        near_key("cancel {{Order Number}} now") == near_key("Cancel {{order id}}  now") == "cancel {{}} now"
    )
    assert near_key("order 12") != near_key("orders 12")


def test_default_recipe_changes_nothing() -> None:
    rows = [row(" a  b "), row(""), row("x" * 9000), row("p", "a"), row("p", "b"), row("p", "a")]
    out, steps = apply(rows)
    assert out == rows and all(o is r for o, r in zip(out, rows, strict=True)) and steps == []


def test_tidy_whitespace() -> None:
    rows = [row("  hello\t\tthere \n\n\n\nbye  ", " a "), row("clean", "a")]
    out, steps = apply(rows, tidy_whitespace=True)
    assert row_prompt(out[0]) == "hello there\n\nbye" and out[0]["reference"] == "a" and out[1] == rows[1]
    assert rows[0]["messages"][0]["content"].startswith("  ")  # the input is not mutated
    assert steps == [
        {
            "fix": "tidy_whitespace",
            "setting": True,
            "removed": 0,
            "added": 0,
            "examples": [{"prompt": "hello there\n\nbye", "label": "a"}],
        }
    ]


def test_empty_and_short_rows() -> None:
    rows = [row("   "), row("ok prompt", ""), row("hi"), row("long enough")]
    out, steps = apply(rows, drop_empty=True, min_chars=5)
    assert [row_prompt(r) for r in out] == ["long enough"]
    assert [(s["fix"], s["removed"]) for s in steps] == [("empty", 2), ("min_chars", 1)]


def test_too_long_uses_chars_over_four() -> None:
    rows = [
        row("x" * 255, "a"),
        row("x" * 256, "a"),
        row("x" * 300),
    ]  # 64 tokens ~ 256 characters, label included
    out, steps = apply(rows, max_len=64, too_long="drop")
    assert out == [rows[0]] and steps[0]["removed"] == 2


def test_conflicts_drop_and_majority() -> None:
    rows = [row("p", "a"), row("P ", "a"), row("p", "b"), row("q", "a"), row("t", "x"), row("t", "y")]
    dropped, steps = apply(rows, conflicts="drop")
    assert dropped == [rows[3]] and steps[0]["removed"] == 5
    majority, steps = apply(rows, conflicts="majority")
    assert [row_label(r) for r in majority if row_prompt(r).strip().lower() == "p"] == ["a", "a"]
    assert len([r for r in majority if row_prompt(r) == "t"]) == 1 and steps[0]["removed"] == 2
    # a tie is broken by the seed, the same way every time
    assert apply(rows, conflicts="majority", seed=7)[0] == apply(rows, conflicts="majority", seed=7)[0]
    winners = {
        next(row_label(r) for r in apply(rows, conflicts="majority", seed=s)[0] if row_prompt(r) == "t")
        for s in range(20)
    }
    assert winners == {"x", "y"}


def test_duplicates_one_and_cap() -> None:
    rows = [row("p", "a")] * 4 + [row("p", "b"), row("q", "a"), row("q", "a")]
    one, steps = apply(rows, duplicates="one")
    assert len(one) == 3 and steps[0]["removed"] == 4 and len(steps[0]["examples"]) == 4
    capped, steps = apply(rows, duplicates="cap", max_copies=2)
    assert len(capped) == 5 and steps[0] == {**steps[0], "fix": "duplicates", "setting": "cap", "removed": 2}


def test_near_duplicates_group_digits_and_placeholders() -> None:
    rows = [
        row("Track order 123"),
        row("track ORDER 9"),
        row("track order {{Order Number}}"),
        row("track order {{x}}"),
        row("track order 5", "b"),
        row("cancel order 5"),
    ]
    out, steps = apply(rows, near_duplicates="one")
    assert out == [rows[0], rows[2], rows[4], rows[5]] and steps[0]["removed"] == 2


def test_overlap_drops_prompts_in_test_or_gold() -> None:
    rows = [row("seen in test"), row("Seen  in TEST"), row("fresh")]
    out, steps = apply(rows, overlap="drop_from_train", eval_keys={prompt_key("seen in test")})
    assert out == [rows[2]] and steps[0]["removed"] == 2


def _classes() -> list[dict[str, Any]]:
    return (
        [row(f"a{i}", "a") for i in range(30)]
        + [row(f"b{i}", "b") for i in range(10)]
        + [row(f"c{i}", "c") for i in range(5)]
    )


def test_balance_cap_and_oversample_counts() -> None:
    rows = _classes()
    capped, steps = apply(rows, balance="cap", balance_ratio=3.0)  # cap at 3 x 5 = 15
    counts = {label: sum(row_label(r) == label for r in capped) for label in "abc"}
    assert counts == {"a": 15, "b": 10, "c": 5} and steps[0]["removed"] == 15
    over, steps = apply(rows, balance="oversample", balance_ratio=3.0)  # median 10: c 5 -> 10, b stays
    counts = {label: sum(row_label(r) == label for r in over) for label in "abc"}
    assert counts == {"a": 30, "b": 10, "c": 10} and steps[0]["added"] == 5 and steps[0]["removed"] == 0
    limited, _ = apply(rows, balance="oversample", balance_ratio=1.5)  # never past 1.5 x its own size
    assert sum(row_label(r) == "c" for r in limited) == 7
    assert apply(rows, balance="cap", seed=4)[0] == apply(rows, balance="cap", seed=4)[0]
    assert apply(rows, balance="cap", seed=4)[0] != apply(rows, balance="cap", seed=5)[0]


def test_validation_role_and_open_tasks_skip_class_fixes() -> None:
    rows = _classes() + [row("p", "a"), row("p", "b")]
    out, steps = apply(rows, role="val", balance="oversample")
    assert out == rows and steps == []
    out, steps = apply(rows, task="extract", balance="cap", conflicts="drop")
    assert out == rows and steps == []


def test_order_of_operations() -> None:
    rows = [
        row("p ", " a"),
        row("p", "a"),
        row("p", "b"),
        row("x" * 400, "b"),
        row("x" * 400, "a"),
        row("q 1"),
        row("q 2"),
    ]
    out, steps = apply(
        rows,
        tidy_whitespace=True,
        too_long="drop",
        conflicts="majority",
        duplicates="one",
        near_duplicates="one",
        max_len=64,
    )
    assert [s["fix"] for s in steps] == [
        "tidy_whitespace",
        "too_long",
        "conflicts",
        "duplicates",
        "near_duplicates",
    ]
    # tidy made the first two rows identical before conflicts and duplicates; dropping the long rows came before
    # conflicts, so the "x" prompt never counted as one
    assert [s["removed"] for s in steps] == [0, 2, 1, 1, 1]
    assert [(row_prompt(r), row_label(r)) for r in out] == [("p", "a"), ("q 1", "a")]


# -- building the rows a run uses ---------------------------------------------------------------------------------


def test_default_recipe_returns_exactly_the_round_one_rows(lab: Path) -> None:
    for limit in (None, 300):
        cfg = config(seed=11, limit=limit)
        round_one = split_rows(load_split("tickets", "train", lab), 0.05, 11, limit)
        train, val, report = build_training_rows(cfg, lab)
        assert (train, val) == round_one and load_training_rows(cfg, lab) == round_one
        assert report["steps"] == [] and report["rows_in"] == {"train": 1200, "extra": 0}
        assert report["rows_out"] == {"train": len(train), "val": len(val)}
        assert report["classes_before"] == {"billing": 600, "tech": 600}


def test_recipe_changes_config_sha() -> None:
    assert config_sha(config()) != config_sha(config(recipe={"duplicates": "one"}))
    assert config_sha(config()) == config_sha(config(recipe={}))


def test_validation_is_carved_after_cleaning_and_never_oversampled(lab: Path) -> None:
    rows = read_split(lab, "train")
    for i, item in enumerate(rows):
        item["reference"] = "tech" if i % 10 == 0 else "billing"
        if i % 7 == 0:
            item["messages"] = rows[0]["messages"]  # exact copies of row 0's prompt (row 0 is "tech")
    rewrite_split(lab, "train", rows)
    cfg = config(seed=3, recipe={"conflicts": "drop", "duplicates": "one", "balance": "oversample"})
    train, val, report = build_training_rows(cfg, lab)
    assert {prompt_key(row_prompt(r)) for r in train}.isdisjoint({prompt_key(row_prompt(r)) for r in val})
    assert len({id(r) for r in val}) == len(val) and len({r["id"] for r in val}) == len(val)
    assert [s["fix"] for s in report["steps"]] == ["conflicts", "duplicates", "balance"]
    assert (
        report["steps"][0]["removed"] == 172 and report["steps"][-1]["added"] > 0
    )  # every 7th row shares row 0's prompt
    tech_train = sum(row_label(r) == "tech" for r in train)
    assert report["classes_after"] == {"billing": report["classes_after"]["billing"], "tech": tech_train}
    assert len(train) == report["rows_out"]["train"] and len(val) == report["rows_out"]["val"]
    assert (train, val) == build_training_rows(cfg, lab)[:2]  # same seed, same rows


def test_report_is_written_to_the_run_folder(lab: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = config(recipe={"duplicates": "one"})
    train, _ = load_training_rows(cfg, lab, report_to=run_dir)
    report = json.loads((run_dir / "data_report.json").read_text(encoding="utf-8"))
    assert report["rows_out"]["train"] == len(train) and report["steps"][0]["fix"] == "duplicates"


def test_extra_datasets_limit_and_weight(lab: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_dataset(tmp_path, monkeypatch, "more", "categorize", rows=200)
    extra_path = lab / "datasets" / "more" / "train.jsonl"
    extra = [
        {**r, "messages": [{"role": "user", "content": f"more {i}"}]}
        for i, r in enumerate(read_split(lab, "train")[:200])
    ]
    extra_path.write_text("\n".join(json.dumps(r) for r in extra) + "\n", encoding="utf-8")
    base = config()
    for weight, mixed in ((2.0, 100), (0.5, 25), (1.0, 50)):
        cfg = config(extra_datasets=[{"dataset_id": "more", "limit": 50, "weight": weight}])
        train, val, report = build_training_rows(cfg, lab)
        assert report["rows_in"] == {"train": 1200, "extra": 50}
        more_val = [r for r in val if row_prompt(r).startswith("more ")]
        repeats = len({row_prompt(r) for r in more_val})  # a prompt mixed in twice lands in validation once
        assert len(more_val) == repeats and sum(row_prompt(r).startswith("more ") for r in train) <= mixed
        if weight <= 1.0:
            assert len(train) + len(val) == 1200 + mixed
        else:
            assert len(train) + len(val) == 1200 + mixed - repeats
        step = report["steps"][-1]
        assert step["fix"] == "extra_dataset" and step["added"] - step["removed"] == mixed - 50
        assert all("_extra" not in r for r in train + val)
    assert len(build_training_rows(base, lab)[0]) == 1140
    # extra datasets are cleaned like the main one before they are weighted
    extra_path.write_text("\n".join(json.dumps(r) for r in extra[:10] * 3) + "\n", encoding="utf-8")
    cfg = config(recipe={"duplicates": "one"}, extra_datasets=[{"dataset_id": "more", "weight": 2.0}])
    train, val, report = build_training_rows(cfg, lab)
    assert report["rows_in"]["extra"] == 30 and report["steps"][0]["removed"] == 20
    assert sum(row_prompt(r).startswith("more ") for r in train + val) == 20
    make_dataset(tmp_path, monkeypatch, "spans", "extract", rows=30)
    with pytest.raises(ValueError, match="extract dataset"):
        build_training_rows(config(extra_datasets=[{"dataset_id": "spans"}]), lab)


# -- issues ------------------------------------------------------------------------------------------------------


def _messy(lab: Path) -> list[dict[str, Any]]:
    """1200 rows: 60 exact copies, 40 near copies, 10 conflicting, 20 empty, 30 too long, 25 seen in test, 9:1 classes."""
    rows = read_split(lab, "train")
    test = read_split(lab, "test")
    for i, item in enumerate(test):
        item["messages"] = [{"role": "user", "content": f"held out {word(i)}"}]
    rewrite_split(lab, "test", test)
    for i, item in enumerate(rows):
        item["reference"] = "tech" if i % 10 == 0 else "billing"
        item["messages"] = [{"role": "user", "content": f"unique question {word(i)} please"}]
    for i in range(60):
        rows[100 + i]["messages"] = rows[0 + i]["messages"]
        rows[100 + i]["reference"] = rows[0 + i]["reference"]
    for i in range(40):
        rows[200 + i]["messages"] = [{"role": "user", "content": f"Near copy of ORDER {i}  please"}]
        rows[200 + i]["reference"] = "billing"
    for i in range(5):
        rows[300 + 2 * i]["messages"] = [{"role": "user", "content": f"conflict {chr(97 + i)}"}]
        rows[301 + 2 * i]["messages"] = [{"role": "user", "content": f"conflict {chr(97 + i)}"}]
        rows[300 + 2 * i]["reference"], rows[301 + 2 * i]["reference"] = "billing", "tech"
    for i in range(20):
        rows[400 + i]["messages"] = [{"role": "user", "content": "   "}]
        rows[400 + i]["reference"] = "billing"
    for i in range(30):
        rows[500 + i]["messages"] = [{"role": "user", "content": f"long {word(i)} " + "x" * 2100}]
    for i in range(25):
        rows[600 + i]["messages"] = test[i]["messages"]
    rewrite_split(lab, "train", rows)
    return rows


def test_find_issues_projections_equal_the_applied_fix(lab: Path) -> None:
    rows = _messy(lab)
    cfg = config()
    found = find_issues(cfg, lab)
    issues = {item["id"]: item for item in found["issues"]}
    assert set(issues) == {
        "duplicates",
        "near_duplicates",
        "conflicts",
        "overlap",
        "balance",
        "too_long",
        "empty",
        "validation_small",
    }
    assert (
        found["rows"] == {"train": 1200, "val": len(build_training_rows(cfg, lab)[1])}
        and found["rows"]["val"] < 200
    )
    counts = {key: item["count"] for key, item in issues.items()}
    assert (
        counts["duplicates"] == 60 + 19 and counts["near_duplicates"] == 39
    )  # the 20 empty rows are copies too
    assert (counts["conflicts"], counts["empty"], counts["too_long"], counts["overlap"]) == (10, 20, 30, 25)
    assert issues["duplicates"]["share"] == round(79 / 1200, 4) and len(issues["duplicates"]["examples"]) == 5
    held = {
        prompt_key(row_prompt(r)) for split in ("test", "gold") for r in load_split("tickets", split, lab)
    }
    for item in found["issues"]:
        for fix in item["fixes"]:
            if fix["target"] != "recipe":
                continue
            out, steps = apply_recipe(
                rows, fix["setting"], task="categorize", max_len=512, eval_keys=held, role="train", seed=1
            )
            assert fix["rows_after"] == len(out) == 1200 - fix["removes"] + fix["adds"], (item["id"], fix)
            assert fix["removes"] == sum(s["removed"] for s in steps) and fix["adds"] == sum(
                s["added"] for s in steps
            )
    # recommendations: duplicates (6.6%), near copies (3.3% more than exact), conflicts, overlap, empty; no cap (9:1 loses too much);
    # too long is 2.5% of rows, under the 5% that makes dropping worth it
    assert (
        issues["too_long"]["recommended"] == "truncate" and issues["balance"]["recommended"] == "none"
    )  # a 9:1 cap would discard over 30%
    assert found["recommended_recipe"] == {
        "drop_empty": True,
        "duplicates": "one",
        "near_duplicates": "one",
        "conflicts": "drop",
        "overlap": "drop_from_train",
    }
    small = issues["validation_small"]
    assert small["fixes"][0]["setting"] == {"val_fraction": 0.15} and small["fixes"][0]["target"] == "data"
    val_before = build_training_rows(config(), lab)[1]
    raised = build_training_rows(config(val_fraction=0.15), lab)
    assert len(raised[1]) > len(val_before) and small["fixes"][0]["rows_after"] == len(
        raised[0]
    )  # the share is capped at 15%, so it may stay under 200


def test_issues_only_when_they_exist_and_soft_thresholds(lab: Path) -> None:
    rows = read_split(lab, "train")
    for i, item in enumerate(rows):
        item["messages"] = [{"role": "user", "content": f"ticket {word(i)}"}]
    rewrite_split(lab, "train", rows)
    clean = find_issues(config(val_fraction=0.2), lab)
    assert clean["issues"] == [] and clean["recommended_recipe"] == {}
    rows[1]["messages"] = rows[0]["messages"]
    rows[1]["reference"] = rows[0]["reference"]
    for i in range(0, 1200, 3):  # 2:1 classes: reported as information, not fixed
        rows[i]["reference"] = "billing"
    rewrite_split(lab, "train", rows)
    issues = {item["id"]: item for item in find_issues(config(val_fraction=0.2), lab)["issues"]}
    assert issues["duplicates"]["recommended"] == "keep" and issues["duplicates"]["severity"] == "info"
    assert issues["balance"]["recommended"] == "none" and issues["balance"]["severity"] == "info"
    assert "near_duplicates" not in issues and "conflicts" not in issues


# -- routes ------------------------------------------------------------------------------------------------------


def test_issue_and_preview_routes(lab: Path) -> None:
    from dgx_lab.api.app import create_app

    _messy(lab)
    api = TestClient(create_app(serve_frontend=False))
    found = api.post("/api/training/data/issues", json=RAW)
    assert found.status_code == 200 and found.json() == find_issues(config(), lab)
    quick = api.post("/api/training/data/issues", json={**RAW, "preset": "quick"}).json()
    assert quick["rows"]["train"] == 1200  # issues look at every row; the preset's limit applies to the run
    recipe = found.json()["recommended_recipe"]
    preview = api.post("/api/training/data/preview", json={"config": {**RAW, "data": {"recipe": recipe}}})
    assert preview.status_code == 200
    assert preview.json() == build_training_rows(config(recipe=recipe), lab)[2]
    assert [s["fix"] for s in preview.json()["steps"]] == [
        "empty",
        "conflicts",
        "duplicates",
        "near_duplicates",
        "overlap",
    ]
    bad = api.post(
        "/api/training/data/preview", json={"config": {**RAW, "data": {"recipe": {"duplicates": "all"}}}}
    )
    assert bad.status_code == 400 and "recipe duplicates must be one of" in bad.json()["detail"]
    assert api.post("/api/training/data/issues", json={**RAW, "hyper": {"epochs": 0}}).status_code == 400
    assert api.post("/api/training/data/issues", json={**RAW, "base_model": "ghost"}).status_code == 404
    assert (
        api.post("/api/training/data/preview", json={"config": {**RAW, "dataset_id": "ghost"}}).status_code
        == 404
    )


def test_preflight_reports_issues_and_post_recipe_facts(lab: Path) -> None:
    from dgx_lab.training.preflight import preflight

    _messy(lab)
    plain = preflight(RAW, lab)
    fixed = preflight({**RAW, "data": {"recipe": {"duplicates": "one", "drop_empty": True}}}, lab)
    assert [item["id"] for item in plain["issues"]] == [item["id"] for item in fixed["issues"]]
    assert plain["issues"] == find_issues(config(), lab)["issues"]
    assert fixed["data_report"]["rows_out"] == {
        "train": fixed["data"]["train_rows"],
        "val": fixed["data"]["val_rows"],
    }
    assert (
        fixed["data"]["train_rows"] + fixed["data"]["val_rows"] == 1200 - 20 - 60
    )  # blanks go first, then 60 copies
    assert (
        fixed["data"]["duplicate_share"] < 0.01 < plain["data"]["duplicate_share"]
    )  # only the 10 conflicting rows repeat
    assert fixed["estimate"]["total_steps"] == 2 * -(-fixed["data"]["train_rows"] // 64)


def test_a_cheap_class_cap_is_recommended_but_a_costly_one_is_not(lab: Path) -> None:
    rows = read_split(lab, "train")
    for i, item in enumerate(rows):
        item["messages"] = [{"role": "user", "content": f"unique question {word(i)} please"}]
        item["reference"] = (
            "billing" if i < 700 else "tech" if i < 1000 else "refund"
        )  # 700 : 300 : 200, a 3.5x spread
    rewrite_split(lab, "train", rows[:1200])
    mild = {item["id"]: item for item in find_issues(config(), lab)["issues"]}["balance"]
    assert mild["recommended"] == "cap" and mild["fixes"][0]["removes"] < 0.3 * 1200  # keeps most of the data
    for i, item in enumerate(rows):
        item["reference"] = "refund" if i % 50 == 0 else "billing"  # 49:1, a cap would keep almost nothing
    rewrite_split(lab, "train", rows[:1200])
    costly = {item["id"]: item for item in find_issues(config(), lab)["issues"]}["balance"]
    assert costly["recommended"] == "none" and costly["fixes"][0]["removes"] > 0.3 * 1200


def test_a_row_limit_also_shrinks_validation(lab: Path) -> None:
    full_train, full_val, _ = build_training_rows(config(val_fraction=0.2), lab)
    train, val, _ = build_training_rows(config(val_fraction=0.2, limit=100), lab)
    assert len(train) == 100 and len(full_val) > 100
    assert len(val) == 100 and val == full_val[:100]  # 100 * 0.2 / 0.8 = 25, floored to a useful 100


# -- stratified validation split and simple baselines -------------------------------------------------------------


def _labelled(spec: dict[str, int]) -> list[dict[str, Any]]:
    """Rows with a unique prompt each, ``spec[label]`` of each label."""
    labels = [label for label, n in spec.items() for _ in range(n)]
    return [row(f"question {word(i)}", label) for i, label in enumerate(labels)]


def _by_label(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(map(row_label, rows)).items()))


def test_stratified_split_keeps_each_label_share() -> None:
    rows = _labelled({"a": 700, "b": 250, "c": 45, "d": 5, "e": 1})
    train, val = split_rows(rows, 0.1, seed=4, stratify=True)
    # 10% of each label, rounded; "d" gets its one row though 0.5 rounds to 0; "e" has one prompt, so it stays in training
    assert _by_label(val) == {"a": 70, "b": 25, "c": 4, "d": 1}
    assert _by_label(train) == {"a": 630, "b": 225, "c": 41, "d": 4, "e": 1}
    assert (train, val) == split_rows(rows, 0.1, seed=4, stratify=True)
    assert val != split_rows(rows, 0.1, seed=5, stratify=True)[1]
    assert {prompt_key(row_prompt(r)) for r in train}.isdisjoint({prompt_key(row_prompt(r)) for r in val})


def test_stratified_split_keeps_repeated_prompts_together() -> None:
    rows = _labelled({"a": 300, "b": 60, "c": 6})
    for i in range(0, 300, 4):
        rows[i + 1]["messages"] = rows[i]["messages"]  # pairs of "a" rows share a prompt
    rows[301]["messages"], rows[301]["reference"] = rows[300]["messages"], "a"  # a prompt with mixed labels
    rows[361]["messages"] = rows[360]["messages"]
    train, val = split_rows(rows, 0.05, seed=2, stratify=True)
    assert len(train) + len(val) == len(rows)
    assert {prompt_key(row_prompt(r)) for r in train}.isdisjoint({prompt_key(row_prompt(r)) for r in val})
    assert set(_by_label(val)) == set(_by_label(train)) == {"a", "b", "c"}


def test_val_split_is_validated_and_random_leaves_old_configs_alone() -> None:
    old = config()
    assert "val_split" not in old["data"] and config(val_split="random") == old
    # the hash an unchanged default config had before val_split existed
    assert config_sha(old) == "2cd6fa380fac77a8cd5861a930834499a5712bd660cce44da749c3d00575e1ee"
    assert config(val_split="stratified")["data"]["val_split"] == "stratified"
    assert config_sha(config(val_split="stratified")) != config_sha(old)
    with pytest.raises(ValueError, match="val_split must be one of random, stratified"):
        config(val_split="by_label")


def test_classes_missing_from_validation_offer_a_stratified_split(lab: Path) -> None:
    rows = read_split(lab, "train")
    for i, item in enumerate(rows):
        item["messages"] = [{"role": "user", "content": f"ticket {word(i)}"}]
        item["reference"] = "refund" if i % 240 == 7 else "billing" if i % 2 else "tech"  # 5 refund rows
    rewrite_split(lab, "train", rows)
    train, val, _ = build_training_rows(config(seed=1), lab)
    assert "refund" in _by_label(train) and "refund" not in _by_label(val)
    card = {item["id"]: item for item in find_issues(config(seed=1), lab)["issues"]}["val_classes"]
    strain, sval, _ = build_training_rows(config(seed=1, val_split="stratified"), lab)
    assert _by_label(sval)["refund"] == 1 and set(_by_label(sval)) == set(_by_label(strain))
    assert card["title"].startswith("Classes missing from validation: 1 label ('refund')")
    assert (card["severity"], card["count"], card["recommended"]) == ("warn", 5, "stratified")
    assert card["fixes"] == [
        {
            "target": "data",
            "setting": {"val_split": "stratified"},
            "label": "Use a stratified split",
            "removes": max(0, len(train) - len(strain)),
            "adds": max(0, len(strain) - len(train)),
            "rows_after": len(strain),
        }
    ]
    # with the fix on, the card stays so it can be undone, and its numbers do not move
    on = {item["id"]: item for item in find_issues(config(seed=1, val_split="stratified"), lab)["issues"]}[
        "val_classes"
    ]
    assert on == card


def test_baselines_match_a_hand_calculation() -> None:
    from dgx_lab.training.baselines import baselines

    train = [row("good great", "A"), row("good", "A"), row("bad awful", "B")]
    val = [row("good", "A"), row("bad", "B"), row("great bad", "B"), row("awful unknown", "B")]
    # Majority: always "A" (2 of 3 training rows), right on 1 of 4.
    # Naive Bayes, add-one over the 4 training words; A has 3 word tokens, B has 2:
    #   P(w|A) = good 3/7, great 2/7, bad 1/7, awful 1/7; P(w|B) = good 1/6, great 1/6, bad 2/6, awful 2/6
    #   "good":          A 2/3*3/7 = .286  vs B 1/3*1/6 = .056       -> A, right
    #   "bad":           A 2/3*1/7 = .095  vs B 1/3*2/6 = .111       -> B, right
    #   "great bad":     A 2/3*2/7*1/7 = .027 vs B 1/3*1/6*2/6 = .019 -> A, wrong
    #   "awful unknown": unknown words are ignored, as "awful" alone  -> B, right
    assert baselines(train, val) == {"majority": 0.25, "naive_bayes": 0.75, "n_train": 3, "n_val": 4}
    # a word in every training prompt (an instruction) is skipped, so it cannot tip the answer
    prefixed = [row(f"label it: {row_prompt(r)}", row_label(r)) for r in train]
    assert baselines(prefixed, val) == baselines(train, val)
    assert baselines([], val) is None and baselines(train, []) is None


def test_preflight_reports_baselines_for_closed_tasks_only(
    lab: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dgx_lab.training.baselines import baselines
    from dgx_lab.training.preflight import preflight

    result = preflight(RAW, lab)
    train, val, _ = build_training_rows(config(), lab)
    assert result["baselines"] == baselines(train, val)
    assert result["baselines"]["n_train"] == len(train) and result["baselines"]["n_val"] == len(val) == 60
    other = make_lab(tmp_path / "other", monkeypatch, rows=200, task="extract")
    assert preflight(RAW, other)["baselines"] is None
