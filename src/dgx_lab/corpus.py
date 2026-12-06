# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Build train / test / gold splits from public Hugging Face datasets."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from dgx_lab.paths import data_root, ensure_data_layout

ROWS_URL = "https://datasets-server.huggingface.co/rows"
_DATASET_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
AG_LABELS = ("World", "Sports", "Business", "Sci/Tech")


@dataclass(frozen=True)
class SplitSlice:
    name: str
    hf_split: str
    offset: int
    length: int


@dataclass(frozen=True)
class CorpusSpec:
    id: str
    name: str
    task: str
    hf_dataset: str
    hf_config: str
    license: str
    slices: tuple[SplitSlice, ...]


CORPORA: tuple[CorpusSpec, ...] = (
    CorpusSpec(
        id="samsum",
        name="SAMSum",
        task="summarize",
        hf_dataset="knkarthick/samsum",
        hf_config="default",
        license="cc-by-nc-4.0",
        slices=(
            SplitSlice("train", "train", 0, 80),
            SplitSlice("test", "test", 0, 20),
            SplitSlice("gold", "validation", 0, 20),
        ),
    ),
    CorpusSpec(
        id="ag-news",
        name="AG News",
        task="categorize",
        hf_dataset="fancyzhx/ag_news",
        hf_config="default",
        license="unspecified-public",
        slices=(
            SplitSlice("train", "train", 0, 80),
            SplitSlice("test", "test", 0, 20),
            SplitSlice("gold", "test", 20, 20),
        ),
    ),
    CorpusSpec(
        id="squad",
        name="SQuAD",
        task="extract",
        hf_dataset="rajpurkar/squad",
        hf_config="plain_text",
        license="cc-by-sa-4.0",
        slices=(
            SplitSlice("train", "train", 0, 80),
            SplitSlice("test", "validation", 0, 20),
            SplitSlice("gold", "validation", 20, 20),
        ),
    ),
    CorpusSpec(
        id="banking77",
        name="Banking77",
        task="route",
        hf_dataset="mteb/banking77",
        hf_config="default",
        license="cc-by-4.0",
        slices=(
            SplitSlice("train", "train", 0, 80),
            SplitSlice("test", "test", 0, 20),
            SplitSlice("gold", "test", 20, 20),
        ),
    ),
)


def corpus_by_id(dataset_id: str) -> Any:
    for spec in CORPORA:
        if spec.id == dataset_id:
            return spec
    # Late import: large_corpus imports this module for split paths and writers.
    from dgx_lab.large_corpus import large_by_id

    return large_by_id(dataset_id)


def assert_dataset_id(dataset_id: str) -> str:
    if not _DATASET_ID.fullmatch(dataset_id):
        raise ValueError(f"Invalid dataset id: {dataset_id}")
    return dataset_id


def dataset_dir(dataset_id: str, root: Path | None = None) -> Path:
    assert_dataset_id(dataset_id)
    return ensure_data_layout(root or data_root()) / "datasets" / dataset_id


def split_path(dataset_id: str, split: str, root: Path | None = None) -> Path:
    if split not in {"train", "test", "gold"}:
        raise ValueError(f"Unknown split: {split}")
    return dataset_dir(dataset_id, root) / f"{split}.jsonl"


def fetch_rows(
    spec: CorpusSpec,
    hf_split: str,
    offset: int,
    length: int,
    *,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    params = {
        "dataset": spec.hf_dataset,
        "config": spec.hf_config,
        "split": hf_split,
        "offset": offset,
        "length": length,
    }
    own = client is None
    http = client or httpx.Client(timeout=60.0)
    try:
        response = http.get(ROWS_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    finally:
        if own:
            http.close()
    return [item["row"] for item in payload.get("rows") or []]


def to_record(spec: CorpusSpec, row: dict[str, Any], split: str, index: int) -> dict[str, Any]:
    if spec.task == "summarize":
        dialogue = str(row.get("dialogue") or "").strip()
        reference = str(row.get("summary") or "").strip()
        prompt = f"Summarize the dialogue in one sentence.\n\n{dialogue}"
    elif spec.task == "categorize":
        label_id = int(row["label"])
        reference = AG_LABELS[label_id]
        text = str(row.get("text") or "").strip()
        labels = ", ".join(AG_LABELS)
        prompt = f"Reply with exactly one label from: {labels}.\n\n{text}"
    elif spec.task == "extract":
        answers = row.get("answers") or {}
        texts = answers.get("text") if isinstance(answers, dict) else None
        reference = str((texts or [""])[0]).strip()
        context = str(row.get("context") or "").strip()
        question = str(row.get("question") or "").strip()
        prompt = (
            "Answer with the shortest span from the context. No extra words.\n\n"
            f"Context: {context}\n\nQuestion: {question}"
        )
    elif spec.task == "route":
        reference = str(row.get("label_text") or "").strip()
        text = str(row.get("text") or "").strip()
        prompt = f"Reply with only the banking intent label.\n\n{text}"
    else:
        raise ValueError(f"Unsupported task: {spec.task}")
    return {
        "id": f"{spec.id}-{split}-{index}",
        "task": spec.task,
        "split": split,
        "source": spec.hf_dataset,
        "license": spec.license,
        "reference": reference,
        "messages": [{"role": "user", "content": prompt}],
    }


def write_split(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_corpus(
    spec: CorpusSpec,
    *,
    root: Path | None = None,
    fetch: Callable[[CorpusSpec, str, int, int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Materialize train/test/gold JSONL. ``fetch`` is injectable for tests."""
    getter = fetch or (lambda s, split, offset, length: fetch_rows(s, split, offset, length))
    counts: dict[str, int] = {}
    dest = dataset_dir(spec.id, root)
    for slice_ in spec.slices:
        rows = getter(spec, slice_.hf_split, slice_.offset, slice_.length)
        records = [to_record(spec, row, slice_.name, i) for i, row in enumerate(rows)]
        records = [record for record in records if record["reference"]]
        write_split(dest / f"{slice_.name}.jsonl", records)
        counts[slice_.name] = len(records)
    manifest = {
        "id": spec.id,
        "name": spec.name,
        "task": spec.task,
        "source": spec.hf_dataset,
        "license": spec.license,
        "counts": counts,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_all(*, root: Path | None = None) -> list[dict[str, Any]]:
    return [build_corpus(spec, root=root) for spec in CORPORA]


def load_split(dataset_id: str, split: str, root: Path | None = None) -> list[dict[str, Any]]:
    path = split_path(dataset_id, split, root)
    if not path.exists():
        raise FileNotFoundError(f"Missing split {dataset_id}/{split}. Run build-datasets first.")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    for manifest in build_all():
        print(f"{manifest['id']}: {manifest['counts']}")


if __name__ == "__main__":
    main()
