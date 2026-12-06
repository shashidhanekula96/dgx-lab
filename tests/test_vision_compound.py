# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
import json
import sys
import threading
import time
from collections import Counter
from io import BytesIO
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL", reason="vision tests need the vision extra (Pillow)")
from PIL import Image  # noqa: E402

from dgx_lab.catalog import dataset_by_id
from dgx_lab.checks import check_dataset
from dgx_lab.jobs import Job, JobCancelled, jobs_dir
from dgx_lab.paths import ensure_data_layout
from dgx_lab.vision import (
    MAX_IMAGE_PIXELS,
    _downstream_status,
    _fit_image,
    _hf_rows,
    _image_bytes,
    _local_rows,
    _make_child_dataset,
    _map_ordered,
    _predict_unlabeled,
    _sample_indices,
    _smoke_path,
    run_compound,
    smoke_status,
)

PINNED = "vllm/vllm-openai@sha256:" + "a" * 64


def _png(size=(8, 8), color="red") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_local_ingestion_keeps_labeled_and_unlabeled_images_and_assigns_splits(tmp_path):
    lab = ensure_data_layout(tmp_path / "lab")
    folder = lab / "images"
    folder.mkdir()
    (folder / "one.png").write_bytes(b"sample")
    (folder / "two.png").write_bytes(b"sample")
    manifest = folder / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"image": "one.png", "label": "cat"}) + "\n" + json.dumps({"image": "two.png"}) + "\n",
        encoding="utf-8",
    )

    grouped = _local_rows({"path": str(folder)}, seed=3, limit=None, root=lab)

    assert sum(map(len, grouped.values())) == 2
    assert {row["reference"] for split in grouped.values() for row in split} == {"cat", None}


def test_local_ingestion_rejects_paths_outside_lab_root(tmp_path):
    lab = ensure_data_layout(tmp_path / "lab")
    external = tmp_path / "outside"
    external.mkdir()
    with pytest.raises(ValueError, match="outside allowed roots"):
        _local_rows({"path": str(external)}, seed=1, limit=None, root=lab)


def test_huggingface_limit_samples_every_label_from_class_grouped_splits(monkeypatch):
    class ClassLabel:
        names = ["angular_leaf_spot", "bean_rust", "healthy"]

        def int2str(self, value):
            return self.names[value]

    class Split:
        """Rows grouped by class, as beans is: a prefix holds one label only."""

        def __init__(self, name):
            self.rows = [
                {"image": {"bytes": _png(), "path": None}, "labels": label, "id": f"{name}-{label}-{i}"}
                for label in range(3)
                for i in range(20)
            ]
            self.rows.append(
                {"image": {"bytes": _png(), "path": None}, "labels": -1, "id": f"{name}-unlabeled"}
            )
            self.column_names = ["image", "labels", "id"]
            self.features = {"image": object(), "labels": ClassLabel()}

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, key):
            return [row[key] for row in self.rows] if isinstance(key, str) else self.rows[key]

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda *, split, **kwargs: Split(split), Image=type("Image", (), {})),
    )
    source = {
        "dataset": "org/beans",
        "splits": {"train": "train", "test": "test", "gold": "validation"},
        "image_field": "image",
        "reference_field": "labels",
    }

    first = _hf_rows(source, limit=6, seed=1)
    second = _hf_rows(source, limit=6, seed=1)

    assert [[row["source_ref"] for row in first[split]] for split in first] == [
        [row["source_ref"] for row in second[split]] for split in second
    ]
    for split in ("train", "test", "gold"):
        counts = Counter(row["reference"] for row in first[split])
        # The one unlabeled row is a group of its own, so it is kept too.
        assert len(first[split]) == 6 and counts[None] == 1
        assert {"angular_leaf_spot", "bean_rust", "healthy"} <= set(counts)
    assert _image_bytes(first["gold"][0]["image"]) == (_png(), "image/png")
    unlimited = _hf_rows(source, limit=None, seed=1)
    assert sum(row["reference"] is None for row in unlimited["train"]) == 1


def test_sample_keeps_every_label_in_proportion_and_is_seeded():
    labels = ["a"] * 50 + ["b"] * 30 + ["c"] * 20

    picked = _sample_indices(labels, 10, seed=4)

    assert picked == _sample_indices(labels, 10, seed=4) and picked == sorted(picked)
    assert Counter(labels[i] for i in picked) == {"a": 5, "b": 3, "c": 2}
    rare = ["a"] * 98 + ["b", "c"]
    assert Counter(rare[i] for i in _sample_indices(rare, 3, seed=1)) == {"a": 1, "b": 1, "c": 1}
    assert len({labels[i] for i in _sample_indices(labels, 2, seed=1)}) == 2
    assert _sample_indices(labels, None, seed=1) == list(range(100))


def test_large_images_are_downscaled_to_fit_the_context_and_small_ones_are_untouched():
    small = _png((64, 48))
    assert _fit_image(small, "image/png") == (small, "image/png")

    data, mime = _fit_image(_png((3000, 2000)), "image/png")

    width, height = Image.open(BytesIO(data)).size
    assert mime == "image/jpeg" and width * height <= MAX_IMAGE_PIXELS
    assert abs(width / height - 1.5) < 0.01


def test_parallel_calls_keep_input_order_and_stop_on_cancel():
    live, peak, lock = [0], [0], threading.Lock()

    def slow(value):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05 if value % 2 else 0.01)
        with lock:
            live[0] -= 1
        return value * 10

    assert list(_map_ordered(slow, range(12), workers=4, cancel_check=lambda: None)) == [
        i * 10 for i in range(12)
    ]
    assert 1 < peak[0] <= 4

    seen = []

    def cancel():
        if len(seen) >= 2:
            raise JobCancelled("stop")

    with pytest.raises(JobCancelled):
        for value in _map_ordered(slow, range(50), workers=2, cancel_check=cancel):
            seen.append(value)
    assert len(seen) == 2


def test_prediction_only_rows_use_the_model_saved_settings(monkeypatch):
    from dgx_lab import vision

    calls = []

    def fake_predict(runner, row, **kwargs):
        calls.append(kwargs)
        return "cat", 1.0, None, None

    monkeypatch.setattr(vision, "predict", fake_predict)
    model = {
        "id": "qwen3-8b",
        "served_name": "qwen3-8b",
        "reasoning": True,
        "defaults": {
            "system_prompt": "",
            "prompt_id": None,
            "generation": {"thinking": False, "concurrency": 2},
        },
    }
    rows = [
        {"id": "labeled", "status": "succeeded", "reference": "cat", "state_text": "kind: cat"},
        {"id": "open", "status": "succeeded", "reference": None, "state_text": "kind: cat"},
        {"id": "broken", "status": "parse_failed", "reference": None, "state_text": ""},
    ]

    out = _predict_unlabeled(
        rows=rows,
        task="categorize",
        model_id="qwen3-8b",
        model=model,
        dataset_id="d",
        downstream_prompt="Classify {state}",
        labels=["cat", "dog"],
        root=None,
        base_url="http://127.0.0.1:8000",
        token="t",
    )

    assert [item["record_id"] for item in out] == ["open"]
    assert calls[0]["generation"]["thinking"] is False and "concurrency" not in calls[0]["generation"]


def test_image_bytes_rejects_malformed_or_unsupported_local_images(tmp_path):
    image = tmp_path / "not-image.txt"
    image.write_text("not an image")
    with pytest.raises(ValueError, match="supported image"):
        _image_bytes(str(image))


def test_compound_summary_preserves_downstream_kpi_failure():
    assert _downstream_status({"status": "failed_kpi"}) == "failed_kpi"
    assert _downstream_status({"status": "succeeded"}) == "scored"


def test_vision_model_requires_matching_arm64_pinned_runtime_smoke(tmp_path, monkeypatch):
    from dgx_lab import model_server

    lab = ensure_data_layout(tmp_path / "lab")
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    monkeypatch.setenv("VLLM_IMAGE", PINNED)
    monkeypatch.setattr("dgx_lab.host.host_platform", lambda: "linux/arm64")
    status_path = _smoke_path("qwen2.5-vl-3b", lab)
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps(
            {
                "status": "passed",
                "model_revision": None,
                "image": PINNED,
                "image_digest": "sha256:" + "a" * 64,
                "platform": "linux/arm64",
            }
        ),
        encoding="utf-8",
    )

    assert model_server._vision_smoke_passed("qwen2.5-vl-3b", None)
    assert not model_server._vision_smoke_passed("qwen2.5-vl-3b", "rev-2")
    assert smoke_status("qwen2.5-vl-3b", lab)["status"] == "passed"
    monkeypatch.setenv("VLLM_IMAGE", "vllm/vllm-openai:latest")
    assert not model_server._vision_smoke_passed("qwen2.5-vl-3b", None)
    assert smoke_status("qwen2.5-vl-3b", lab)["status"] == "stale"
    assert smoke_status("never-run", lab) == {"model_id": "never-run", "status": "not_run"}


def test_generated_dataset_is_catalogued_and_scored_only_on_referenced_rows(tmp_path):
    lab = ensure_data_layout(tmp_path / "lab")
    rows = {split: [] for split in ("train", "test", "gold")}
    for index, split in enumerate(rows):
        rows[split].append(
            {
                "id": f"source-{split}-{index}",
                "split": split,
                "state": {"kind": "cat"},
                "state_text": "kind: cat",
                "image_ref": f"image-{index}.png",
                "image_sha256": f"sha-{index}",
                "reference": "animal",
                "status": "succeeded",
            }
        )
    rows["gold"].append(
        {
            "id": "unlabeled-gold",
            "split": "gold",
            "state": {"kind": "bird"},
            "state_text": "kind: bird",
            "image_ref": "bird.png",
            "image_sha256": "sha-bird",
            "reference": None,
            "status": "succeeded",
        }
    )

    dataset_id, has_eval_labels = _make_child_dataset(
        experiment_id="20261013T000000-exp-test1234",
        task="categorize",
        rows=rows,
        downstream_prompt="Classify {state}",
        root=lab,
        license_name="local",
        eval_split="gold",
    )

    assert has_eval_labels
    card = dataset_by_id(dataset_id, lab_root=lab)
    assert card["ready"] is True
    report = check_dataset(dataset_id, lab)
    assert report["ok"] is True
    assert report["counts"]["gold"] == 1
    assert report["card"]["evaluation_split"] == "gold"


def test_compound_runs_vision_then_downstream_pipeline_and_links_artifacts(tmp_path, monkeypatch):
    from dgx_lab import vision

    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
    monkeypatch.setenv("VLLM_IMAGE", PINNED)
    monkeypatch.setattr("dgx_lab.host.host_platform", lambda: "linux/arm64")
    lab = ensure_data_layout(tmp_path / "lab")
    _smoke_path("vision-model", lab).parent.mkdir(parents=True, exist_ok=True)
    _smoke_path("vision-model", lab).write_text(
        json.dumps(
            {
                "status": "passed",
                "model_revision": "rev-1",
                "image": PINNED,
                "image_digest": "sha256:" + "a" * 64,
                "platform": "linux/arm64",
            }
        ),
        encoding="utf-8",
    )
    cards = {
        "vision-model": {
            "id": "vision-model",
            "modality": "vision",
            "installed": True,
            "served_name": "vision-model",
            "revision": "rev-1",
        },
        "text-model": {
            "id": "text-model",
            "modality": "text",
            "installed": True,
            "served_name": "text-model",
            "revision": "rev-t",
            "tasks": ["categorize"],
            "engine": "vllm",
            "attachable": True,
        },
    }
    monkeypatch.setattr(vision, "model_by_id", lambda model_id, lab_root=None: cards[model_id])
    monkeypatch.setattr(
        vision,
        "_source_rows",
        lambda source, seed, limit, root: (
            {
                "train": [
                    {
                        "image": {"bytes": _png(), "mime_type": "image/png"},
                        "reference": "cat",
                        "source_ref": "train-1",
                    }
                ],
                "test": [
                    {
                        "image": {"bytes": _png(), "mime_type": "image/png"},
                        "reference": "cat",
                        "source_ref": "test-1",
                    },
                    {"image": {"bytes": b"not an image"}, "reference": "cat", "source_ref": "test-broken"},
                ],
                "gold": [
                    {
                        "image": {"bytes": _png(), "mime_type": "image/png"},
                        "reference": "cat",
                        "source_ref": "gold-1",
                    }
                ],
            },
            None,
        ),
    )
    from dgx_lab import model_server

    monkeypatch.setattr(
        model_server,
        "model_server_status",
        lambda: {"model_id": None, "serving_record": {"image_digest": "sha256:pinned"}},
    )
    swaps = []
    monkeypatch.setattr(model_server, "swap_model", lambda model_id, job: swaps.append(model_id))

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"object":"cat"}'}}]}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            assert "127.0.0.1" in args[0]
            assert "data:image/png;base64," in kwargs["json"]["messages"][0]["content"][1]["image_url"]["url"]
            assert kwargs["json"]["response_format"] == {"type": "json_object"}
            return Response()

    monkeypatch.setattr(vision.httpx, "Client", Client)
    monkeypatch.setattr(
        vision, "run_pipeline", lambda **kwargs: {"run_id": "run-linked", "status": "succeeded"}
    )
    job = Job("20261013T000000-compound-123abc", "compound-experiment", "pipeline", {}, jobs_dir(lab))
    config = {
        "name": "mocked",
        "source": {"kind": "local", "license": "local"},
        "vision_model_id": "vision-model",
        "vision_prompt": "Describe the image as JSON",
        "tasks": ["categorize"],
        "models": ["text-model"],
        "eval_split": "gold",
        "downstream_prompt": "Classify {state}",
    }

    result = run_compound(job, config, lab)

    assert result["status"] == "succeeded"
    assert result["runs"][0]["run_id"] == "run-linked"
    assert result["dataset_ids"]
    assert (lab / "vision-experiments" / job.id / "manifest.json").is_file()
    assert (lab / "datasets" / result["dataset_ids"][0] / "card.json").is_file()
    assert swaps == ["vision-model", "text-model"]
    assert result["manifest"]["row_status"]["test"] == {"succeeded": 1, "failed": 1}
    assert any("1 of 4 images gave no usable state" in warning for warning in result["warnings"])
    assert any("one label (cat)" in warning for warning in result["warnings"])
