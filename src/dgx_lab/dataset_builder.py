# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Register any Hugging Face dataset or local file as train/test/gold from a card's ``build:`` block."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
import yaml

from dgx_lab import arena_corpus, corpus, eval_corpus, large_corpus, rlcd_corpus
from dgx_lab.catalog import datasets_config_dir
from dgx_lab.checks import check_dataset, prompt_key
from dgx_lab.corpus import CorpusSpec, assert_dataset_id, dataset_dir
from dgx_lab.jobs import Job
from dgx_lab.paths import assert_under, data_root, ensure_data_layout, load_yaml

TASKS = (
    "categorize",
    "route",
    "extract",
    "summarize",
    "probability",
    "instruct",
    "toolcall",
    "rag",
    "generate",
    "expert",
)
LABEL_TASKS = {"categorize", "route", "probability"}
SPLITS = ("train", "test", "gold")
FIELD_KEYS = ("text", "label", "context", "question", "answer")
PARQUET_URL = "https://datasets-server.huggingface.co/parquet"
SPLITS_URL = "https://datasets-server.huggingface.co/splits"
PAGE = 100
PAGED_CAP = 50_000
_PLACEHOLDER = re.compile(r"\{(labels|text|context|question|answer)\}")
_STAGES = 5


class _Stage:
    """Progress and cancel checks that work with or without a job."""

    def __init__(self, job: Job | None) -> None:
        self.job = job

    def at(self, done: int, message: str) -> None:
        if self.job is None:
            return
        self.job.raise_if_cancelled()
        self.job.progress(done, _STAGES, message)

    def log(self, line: str) -> None:
        if self.job is not None:
            self.job.log(line)


def _hf_dataset(source: str) -> str:
    name = source.split(":", 1)[1].strip()
    if not name:
        raise ValueError(f"empty dataset name in source {source!r}")
    return name


IMPORT_DIRS_ENV = "DGX_LAB_IMPORT_DIRS"


def import_roots() -> list[Path]:
    """Folders ``file:`` sources may read: the lab data root, this checkout, and ``$DGX_LAB_IMPORT_DIRS``."""
    roots = [data_root(), Path(__file__).resolve().parents[2]]
    extra = os.environ.get(IMPORT_DIRS_ENV, "")
    roots += [Path(item).expanduser() for item in extra.split(os.pathsep) if item.strip()]
    return roots


def _file_path(source: str) -> Path:
    raw = os.path.expanduser(source.split(":", 1)[1])
    if os.path.splitext(raw)[1].lower() not in {".jsonl", ".csv", ".parquet"}:
        raise ValueError("file sources must be .jsonl, .csv, or .parquet")
    try:
        path = assert_under(Path(raw), *import_roots())
    except ValueError as exc:
        raise ValueError(
            f"file sources must be under the lab folder ({data_root()}) or this checkout; "
            f"add other folders to {IMPORT_DIRS_ENV}"
        ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {path}")
    return path


def _hf_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        raise ValueError(
            f"Hugging Face returned {exc.response.status_code} for {params.get('dataset')}"
        ) from exc
    except httpx.HTTPError as exc:
        raise ValueError(f"Could not reach Hugging Face: {exc}") from exc


def _paged_spec(dataset: str, config: str) -> CorpusSpec:
    return CorpusSpec(
        id="x", name=dataset, task="", hf_dataset=dataset, hf_config=config, license="", slices=()
    )


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_csv(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _file_rows(path: Path, columns: list[str] | None = None) -> tuple[Iterator[dict[str, Any]], int | None]:
    """Rows of a local file and the row count when it is cheap to know."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        names = pq.ParquetFile(path).schema_arrow.names
        total = pq.ParquetFile(path).metadata.num_rows
        return large_corpus._iter_parquet(path, columns or names), total
    rows = _read_jsonl(path) if suffix == ".jsonl" else _read_csv(path)
    return rows, None


def _columns_of(rows: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for row in rows:
        seen.update(dict.fromkeys(row))
    return list(seen)


def inspect_source(source: str, config: str | None = None, limit: int = 5) -> dict[str, Any]:
    """Columns, a few sample rows, and the available splits of an ``hf:`` or ``file:`` source."""
    limit = max(1, min(int(limit), 50))
    if source.startswith("hf:"):
        dataset = _hf_dataset(source)
        listed = _hf_json(SPLITS_URL, {"dataset": dataset}).get("splits") or []
        splits = [{"config": item["config"], "split": item["split"]} for item in listed]
        if not splits:
            raise ValueError(f"No splits found for {dataset}")
        chosen = config or splits[0]["config"]
        split = next((item["split"] for item in splits if item["config"] == chosen), None)
        if split is None:
            raise ValueError(f"Unknown config {chosen!r} for {dataset}")
        rows = corpus.fetch_rows(_paged_spec(dataset, chosen), split, 0, limit)
        return {"columns": _columns_of(rows), "rows": rows, "splits": splits}
    if source.startswith("file:"):
        path = _file_path(source)
        stream, _ = _file_rows(path)
        rows = list(itertools.islice(stream, limit))
        columns = (
            pq.ParquetFile(path).schema_arrow.names
            if path.suffix.lower() == ".parquet"
            else _columns_of(rows)
        )
        return {"columns": columns, "rows": rows, "splits": []}
    raise ValueError("source must start with hf: or file:")


def _pool(
    stream: Iterable[dict[str, Any]], total: int | None, sample: int | None, seed: int
) -> list[dict[str, Any]]:
    """Keep ``sample`` rows from a stream; everything when the stream is smaller."""
    if sample is None:
        return list(stream)
    if total is None:
        rows = list(stream)
        total = len(rows)
        stream = rows
    if total <= sample:
        return list(stream)
    return large_corpus.reservoir_sample(stream, sample, seed)


def _hf_parquet_files(dataset: str, config: str | None, hf_splits: list[str]) -> list[dict[str, Any]]:
    files = _hf_json(PARQUET_URL, {"dataset": dataset}).get("parquet_files") or []
    configs = list(dict.fromkeys(item["config"] for item in files))
    if not configs:
        return []
    if config in configs:
        chosen = config
    elif config in (None, "", "default"):
        chosen = configs[0]
    else:
        raise ValueError(f"Unknown config {config!r} for {dataset}")
    return [item for item in files if item["config"] == chosen and item["split"] in hf_splits]


def _hf_paged_rows(
    dataset: str, config: str, hf_splits: list[str], cap: int, stage: _Stage
) -> list[dict[str, Any]]:
    spec = _paged_spec(dataset, config)
    rows: list[dict[str, Any]] = []
    for split in hf_splits:
        offset = 0
        while offset < cap:
            stage.at(1, f"fetching {split} rows {offset}")
            page = corpus.fetch_rows(spec, split, offset, PAGE)
            rows.extend(page)
            if len(page) < PAGE:
                break
            offset += PAGE
    return rows


def _load_pool(
    build: dict[str, Any], columns: list[str], root: Path | None, stage: _Stage
) -> list[dict[str, Any]]:
    source = str(build["source"])
    sample = build.get("sample")
    seed = int(build.get("seed", 1))
    if source.startswith("file:"):
        path = _file_path(source)
        stream, total = _file_rows(path, _existing(path, columns))
        stage.at(1, f"reading {path.name}")
        return _check_pool(_pool(stream, total, sample, seed), columns)
    dataset = _hf_dataset(source)
    hf_splits = list(build.get("hf_splits") or ["train"])
    files = _hf_parquet_files(dataset, build.get("config"), hf_splits)
    if not files:
        stage.at(1, "no parquet files listed, paging rows")
        rows = _hf_paged_rows(
            dataset, str(build.get("config") or "default"), hf_splits, int(sample or PAGED_CAP), stage
        )
        return _check_pool(_pool(rows, len(rows), sample, seed), columns)
    paths: list[Path] = []
    for item in files:
        stage.at(1, f"downloading {item['filename']}")
        name = re.sub(
            r"[^A-Za-z0-9._-]+", "_", f"{dataset}-{item['config']}-{item['split']}-{item['filename']}"
        )
        dest = large_corpus._sources(root) / name
        large_corpus._download(item["url"], dest)
        paths.append(dest)
    total = sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
    stream = itertools.chain.from_iterable(
        large_corpus._iter_parquet(path, _existing(path, columns)) for path in paths
    )
    return _check_pool(_pool(stream, total, sample, seed), columns)


def _existing(path: Path, columns: list[str]) -> list[str] | None:
    """Mapped columns for a parquet read. Missing ones are reported by ``_check_pool``."""
    if path.suffix.lower() != ".parquet":
        return None
    names = set(pq.ParquetFile(path).schema_arrow.names)
    return [column for column in columns if column in names]


def _check_pool(rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("The source has no rows")
    available = _columns_of(rows[:50])
    missing = [column for column in columns if column not in available]
    if missing:
        raise ValueError(f"Source has no column {', '.join(missing)}. Available: {', '.join(available)}")
    return rows


def _answer_text(value: Any) -> str:
    if isinstance(value, dict) and "text" in value:
        value = value["text"]
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return "" if value is None else str(value).strip()


def _label_text(value: Any, label_names: list[str] | None) -> str:
    if value is None:
        return ""
    if label_names and re.fullmatch(r"\d+", str(value).strip()):
        index = int(str(value).strip())
        if index >= len(label_names):
            raise ValueError(f"label {index} is outside label_names ({len(label_names)} names)")
        return str(label_names[index]).strip()
    return str(value).strip()


def render_prompt(template: str, values: dict[str, str]) -> str:
    """Fill ``{labels}``, ``{text}``, ``{context}``, ``{question}`` and ``{answer}``; other braces stay as written."""
    return _PLACEHOLDER.sub(lambda match: values.get(match.group(1), ""), template)


def _mapped(build: dict[str, Any], task: str, row: dict[str, Any]) -> dict[str, str]:
    fields = build.get("fields") or {}
    out: dict[str, str] = {}
    for key in FIELD_KEYS:
        column = fields.get(key)
        if not column:
            continue
        value = row.get(column)
        if key == "label":
            out[key] = _label_text(value, build.get("label_names"))
        elif key == "answer":
            out[key] = _answer_text(value)
        else:
            out[key] = "" if value is None else str(value).strip()
    return out


def _split_sizes(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder split that gives every split at least one row."""
    if n < len(SPLITS):
        raise ValueError(f"Need at least {len(SPLITS)} usable rows to fill train, test and gold; got {n}")
    exact = {name: n * ratios[name] for name in SPLITS}
    sizes = {name: max(1, int(exact[name])) for name in SPLITS}
    by_remainder = sorted(SPLITS, key=lambda name: exact[name] - int(exact[name]), reverse=True)
    while sum(sizes.values()) < n:
        for name in by_remainder:
            if sum(sizes.values()) == n:
                break
            sizes[name] += 1
    while sum(sizes.values()) > n:
        name = max(sizes, key=lambda key: sizes[key] - exact[key])
        sizes[name] -= 1
    return sizes


def _dedupe(rows: list[dict[str, str]], template: str, label_text: str) -> list[dict[str, str]]:
    """Drop rows whose rendered prompt repeats an earlier one, so train and eval cannot share a prompt."""
    seen: set[str] = set()
    out = []
    for row in rows:
        key = prompt_key(render_prompt(template, {**row, "labels": label_text}))
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def _reference(task: str, mapped: dict[str, str]) -> str:
    return mapped.get("label", "") if task in LABEL_TASKS else mapped.get("answer", "")


def _render_records(
    card: dict[str, Any], groups: dict[str, list[dict[str, str]]], labels: list[str]
) -> dict[str, list[dict[str, Any]]]:
    build = card["build"]
    label_text = ", ".join(labels)
    out: dict[str, list[dict[str, Any]]] = {}
    for split, group in groups.items():
        records = []
        for index, mapped in enumerate(group):
            prompt = render_prompt(build["prompt"], {**mapped, "labels": label_text})
            fields = {**mapped, "labels": label_text} if labels else dict(mapped)
            records.append(
                large_corpus._record(
                    card["id"],
                    card["task"],
                    str(card["source"]),
                    str(card["license"]),
                    split,
                    index,
                    _reference(card["task"], mapped),
                    prompt,
                )
                | {"fields": fields}
            )
        out[split] = records
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_from_card(card: dict[str, Any], root: Path | None = None, job: Job | None = None) -> dict[str, Any]:
    """Pool, sample, split, render and write the splits a ``build:`` block describes."""
    card = _validated(card)
    build = card["build"]
    lab = ensure_data_layout(root or data_root())
    stage = _Stage(job)
    columns = sorted({str(column) for column in build["fields"].values() if column})
    stage.at(0, "loading source")
    pool = _load_pool(build, columns, lab, stage)
    stage.at(2, f"splitting {len(pool)} rows")
    mapped = [_mapped(build, card["task"], row) for row in pool]
    keep = [
        row
        for row in mapped
        if _reference(card["task"], row) and any(row.get(k) for k in ("text", "context", "question"))
    ]
    if not keep:
        raise ValueError("No usable rows after mapping fields")
    labels: list[str] = []
    if card["task"] in LABEL_TASKS - {"probability"}:
        # The full label set, so a class that only lands in test or gold is still offered in every prompt.
        labels = list(build.get("label_names") or sorted({row["label"] for row in keep}))
    unique = _dedupe(keep, build["prompt"], ", ".join(labels))
    stage.log(f"{len(keep) - len(unique)} duplicate prompts dropped before splitting")
    ordered = large_corpus.shuffled(unique, int(build["seed"]))
    sizes = _split_sizes(len(ordered), build["ratios"])
    groups: dict[str, list[dict[str, str]]] = {}
    start = 0
    for name in SPLITS:
        groups[name] = ordered[start : start + sizes[name]]
        start += sizes[name]
    stage.at(3, "writing splits")
    records = _render_records(card, groups, labels)
    dest = dataset_dir(card["id"], lab)
    counts: dict[str, int] = {}
    for name, rows in records.items():
        large_corpus._write_jsonl(dest / f"{name}.jsonl", rows)
        counts[name] = len(rows)
    stage.at(4, "writing manifest")
    manifest = {
        "id": card["id"],
        "name": card["name"],
        "task": card["task"],
        "source": card["source"],
        "license": card["license"],
        "rows": len(ordered),
        "pooled": len(pool),
        "labels": labels,
        "counts": counts,
        "sha256": {name: _sha256(dest / f"{name}.jsonl") for name in SPLITS},
        "build": build,
        "built_at": datetime.now(UTC).isoformat(),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    return manifest


def _builtin_builder(card: dict[str, Any], lab: Path):
    """The hard-coded builder for a card with no ``build:`` block."""
    dataset_id = card["id"]
    source = str(card.get("source") or "")
    dest = dataset_dir(dataset_id, lab)
    if source.startswith("generate:"):
        kind = source.split(":", 1)[1]
        module = (
            rlcd_corpus
            if kind.startswith("rlcd-")
            else eval_corpus
            if kind in eval_corpus.KINDS
            else arena_corpus
        )
        return lambda: module.write_splits(kind, dest)
    if any(spec.id == dataset_id for spec in corpus.CORPORA):
        return lambda: corpus.build_corpus(corpus.corpus_by_id(dataset_id), root=lab)
    named = {
        "dbpedia-14": large_corpus.build_dbpedia,
        "squad-v2": large_corpus.build_squad,
        "bitext-category": large_corpus.build_bitext,
    }
    builder = named.get(dataset_id)
    if builder is None and dataset_id.startswith("support-"):
        builder = large_corpus.build_support

    def run() -> Any:
        (dest / "manifest.json").unlink(missing_ok=True)
        return builder(lab)

    return run if builder else None


def load_card(dataset_id: str, config_root: Path | None = None) -> dict[str, Any]:
    assert_dataset_id(dataset_id)
    path = datasets_config_dir(config_root) / f"{dataset_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown dataset: {dataset_id}")
    return load_yaml(path)


def build_dataset(
    dataset_id: str,
    root: Path | None = None,
    job: Job | None = None,
    config_root: Path | None = None,
) -> dict[str, Any]:
    """Build one dataset from its card, then run the data checks."""
    card = load_card(dataset_id, config_root)
    card.setdefault("id", dataset_id)
    lab = ensure_data_layout(root or data_root())
    if card.get("build"):
        result = build_from_card(card, lab, job)
        counts = result["counts"]
    else:
        builder = _builtin_builder(card, lab)
        if builder is None:
            raise ValueError(f"{dataset_id} has no build: block and no built-in builder")
        stage = _Stage(job)
        stage.at(0, "building with the built-in builder")
        builder()
        counts = {name: _count(dataset_dir(dataset_id, lab) / f"{name}.jsonl") for name in SPLITS}
    if job is not None:
        job.raise_if_cancelled()
        job.progress(_STAGES - 1, _STAGES, "running data checks")
    report = check_dataset(dataset_id, lab)
    if job is not None:
        job.progress(_STAGES, _STAGES, "done")
    return {"dataset_id": dataset_id, "counts": counts, "ok": report["ok"], "summary": report["summary"]}


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _validated(card: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized copy of the card or raise ValueError."""
    if not isinstance(card, dict):
        raise ValueError("card must be an object")
    out = dict(card)
    out["id"] = assert_dataset_id(str(out.get("id") or ""))
    if out.get("task") not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)}")
    out["name"] = str(out.get("name") or out["id"])
    out["license"] = str(out.get("license") or "unspecified")
    if str(out.get("local_dir") or out["id"]) != out["id"]:
        raise ValueError("local_dir must equal the dataset id")
    out["local_dir"] = out["id"]
    build = out.get("build")
    if build is not None:
        out["build"] = _validated_build(out, build)
        out["source"] = str(out.get("source") or out["build"]["source"])
    elif not out.get("source"):
        raise ValueError("source is required")
    return out


def _validated_build(card: dict[str, Any], build: Any) -> dict[str, Any]:
    if not isinstance(build, dict):
        raise ValueError("build must be an object")
    out = dict(build)
    source = str(out.get("source") or "")
    if not source.startswith(("hf:", "file:")):
        raise ValueError("build.source must start with hf: or file:")
    ratios = out.get("ratios")
    if not isinstance(ratios, dict) or set(ratios) != set(SPLITS):
        raise ValueError("build.ratios needs train, test and gold")
    try:
        out["ratios"] = {name: float(ratios[name]) for name in SPLITS}
    except (TypeError, ValueError) as exc:
        raise ValueError("build.ratios must be numbers") from exc
    if any(value < 0 for value in out["ratios"].values()) or abs(sum(out["ratios"].values()) - 1) > 1e-6:
        raise ValueError("build.ratios must be non-negative and sum to 1")
    if out["ratios"]["train"] <= 0 or out["ratios"]["gold"] <= 0:
        raise ValueError("build.ratios needs a positive train and gold share")
    if not isinstance(out.get("fields"), dict):
        raise ValueError("build.fields is required")
    fields = {key: out["fields"].get(key) or None for key in FIELD_KEYS}
    reference_key = "label" if card["task"] in LABEL_TASKS else "answer"
    if not fields[reference_key]:
        raise ValueError(f"build.fields.{reference_key} is required for task {card['task']}")
    if not any(fields[key] for key in ("text", "context", "question")):
        raise ValueError("build.fields needs a text, context or question column")
    out["fields"] = fields
    if not str(out.get("prompt") or "").strip():
        raise ValueError("build.prompt is required")
    sample = out.get("sample")
    if sample is not None and (int(sample) < 3):
        raise ValueError("build.sample must be at least 3")
    out["sample"] = int(sample) if sample is not None else None
    out["seed"] = int(out.get("seed", 1))
    if source.startswith("hf:"):
        out["hf_splits"] = list(out.get("hf_splits") or ["train"])
    if out.get("label_names") is not None:
        out["label_names"] = [str(name) for name in out["label_names"]]
    return out


def _write_card(card: dict[str, Any], config_root: Path | None, *, overwrite: bool) -> dict[str, Any]:
    card = _validated(card)
    directory = datasets_config_dir(config_root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{card['id']}.yaml"
    if path.exists() and not overwrite:
        raise ValueError(f"Dataset {card['id']} already exists")
    if not path.exists() and overwrite:
        raise FileNotFoundError(f"Unknown dataset: {card['id']}")
    path.write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return card


def create_dataset_card(card: dict[str, Any], config_root: Path | None = None) -> dict[str, Any]:
    """Validate and write ``configs/datasets/<id>.yaml``. Refuses to overwrite."""
    return _write_card(card, config_root, overwrite=False)


def update_dataset_card(
    dataset_id: str, card: dict[str, Any], config_root: Path | None = None
) -> dict[str, Any]:
    """Replace an existing card. The id in the body must match."""
    assert_dataset_id(dataset_id)
    if str(card.get("id") or dataset_id) != dataset_id:
        raise ValueError("card id must match the dataset id")
    return _write_card({**card, "id": dataset_id}, config_root, overwrite=True)
