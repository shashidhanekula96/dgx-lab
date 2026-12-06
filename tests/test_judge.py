# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
from __future__ import annotations

import httpx
import pytest

from dgx_lab.judge import judge_case, judge_cases, judge_meta, load_rubric, parse_verdict, rubric_sha
from dgx_lab.libraries import library_for_task, require_library
from dgx_lab.scoring import aggregate_metrics, score_case

URL = "http://127.0.0.1:8000"


def _client(replies: list[str], seen: list[dict] | None = None) -> httpx.Client:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append({"auth": request.headers["authorization"], "body": request.read()})
        return httpx.Response(200, json={"choices": [{"message": {"content": queue.pop(0)}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"score": 5, "reason": "good"}', (5, "good")),
        ('```json\n{"score": 2, "reason": "meh"}\n```', (2, "meh")),
        ('<think>I think 1 maybe</think>{"score": 4, "reason": "ok"}', (4, "ok")),
        ("3", (3, "")),
        ("Score: 4 out of 5", (4, "Score: 4 out of 5")),
        ("no idea", None),
        ("The candidate misses 3 of the key points; I'd rate it 1.", None),
        ('{"score": 2, "reason": "covers 5 facts', (2, '{"score": 2, "reason": "covers 5 facts')),
        ('{"score": 9}', None),
        ("", None),
    ],
)
def test_parse_verdict(text, expected):
    assert parse_verdict(text) == expected


def test_normalization_and_pass():
    kw = dict(task="summarize", base_url=URL, token="t", judge_model="m")
    got = [judge_case("p", "r", "q", client=_client([f'{{"score": {s}}}']), **kw) for s in (1, 3, 4, 5)]
    assert [g["judge_score"] for g in got] == [0.0, 0.5, 0.75, 1.0]
    assert [g["judge_ok"] for g in got] == [False, False, True, True]
    bad = judge_case("p", "r", "q", client=_client(["garbage"]), **kw)
    assert bad["judge_score"] == 0.0 and bad["judge_format_ok"] is False and bad["judge_ok"] is False


def test_request_shape():
    seen: list[dict] = []
    judge_case(
        "pred",
        "ref",
        "prompt",
        task="other",
        base_url=URL,
        token="tok",
        judge_model="mm",
        client=_client(['{"score": 5}'], seen),
    )
    assert seen[0]["auth"] == "Bearer tok"
    body = seen[0]["body"].decode().replace(" ", "")
    assert '"temperature":0' in body and '"enable_thinking":false' in body and '"model":"mm"' in body


def test_refuses_remote_and_tokenless():
    with pytest.raises(ValueError, match="loopback"):
        judge_case(
            "p", "r", "q", task="summarize", base_url="https://example.com", token="t", judge_model="m"
        )
    with pytest.raises(ValueError, match="TOKEN"):
        judge_case("p", "r", "q", task="summarize", base_url=URL, token="", judge_model="m")


def test_judge_cases_and_aggregate():
    base = [
        {
            "id": str(i),
            "prompt": "p",
            "reference": "the cat sat",
            "prediction": "the cat sat",
            "latency_ms": 10.0,
            **score_case("summarize", "the cat sat", {"reference": "the cat sat"}),
        }
        for i in range(3)
    ]
    rows: list[int] = []
    client = _client(['{"score": 5}', '{"score": 2}', "nope"])
    out = judge_cases(
        base,
        task="summarize",
        judge_model="m",
        base_url=URL,
        token="t",
        on_row=lambda i, c: rows.append(i),
        client=client,
    )
    assert rows == [0, 1, 2] and "judge_score" not in base[0]
    metrics = aggregate_metrics(out, require_library("judge", "summarize"))
    assert metrics["judge_score_mean"] == pytest.approx((1.0 + 0.25 + 0.0) / 3)
    assert metrics["judge_pass_rate"] == pytest.approx(1 / 3)
    assert metrics["judge_format_rate"] == pytest.approx(2 / 3)
    assert metrics["primary_value"] == metrics["judge_score_mean"]
    assert metrics["interval"]["metric"] == "judge_score_mean"


def test_judge_cases_owns_one_client(monkeypatch):
    made: list[httpx.Client] = []
    real = httpx.Client

    def factory(*args, **kwargs):
        client = real(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})
            )
        )
        made.append(client)
        return client

    monkeypatch.setattr("dgx_lab.judge.httpx.Client", factory)
    out = judge_cases(
        [{"prediction": "a"}, {"prediction": "b"}], task="extract", judge_model="m", base_url=URL, token="t"
    )
    assert len(made) == 1 and [o["judge_score"] for o in out] == [0.75, 0.75]


def test_default_library_unchanged():
    assert library_for_task("summarize")["id"] == "token-overlap"
    assert library_for_task("extract")["id"] == "span"
    assert require_library("judge", "extract")["scorer_id"] == "judge-v1"


def test_meta():
    meta = judge_meta("summarize", "m")
    assert meta == {
        "judge_model": "m",
        "judge_rubric_sha": rubric_sha(load_rubric("summarize")["prompt"]),
        "judge_rubric": "summarize",
    }
    assert judge_meta("categorize", "m")["judge_rubric"] == "generic"


def test_legacy_rubric_hashes_are_stable():
    # Moving the rubrics into configs/judges must not change the hash recorded on earlier runs.
    assert (
        rubric_sha(load_rubric("summarize")["prompt"])
        == "b27e1437505c06e9b6052c83f9b57374ac59bce743bdb5bdde1f5f082e97d780"
    )
    assert (
        rubric_sha(load_rubric("extract")["prompt"])
        == "99b22636ff599e10e682abdff06c6b7ea96f4e44ed557261228e3cc61c54a496"
    )
    assert (
        rubric_sha(load_rubric("generic")["prompt"])
        == "186cbb6109ca3f555e2367b90e4ff4fd81a9e95431f6e50563237716094e8916"
    )
