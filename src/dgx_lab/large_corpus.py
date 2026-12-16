# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Materialize 100,000-row public sets and split them 80/10/10.

The first 100,000 kept rows are used, in source order, so a rebuild of an
unchanged upstream file produces the same JSONL.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from dgx_lab.checks import prompt_key
from dgx_lab.corpus import dataset_dir, split_path
from dgx_lab.paths import data_root, ensure_data_layout

TOTAL_ROWS = 100_000
SPLIT_SIZES = {"train": 80_000, "test": 10_000, "gold": 10_000}
RESERVOIR_SEED = 0
# Split seed is not the reservoir seed. The same seed leaves a class-sorted
# reservoir skeleton inside the train cut.
SPLIT_SEED = 1
TEXT_CAP = 8_000

SUPPORT_URL = "https://huggingface.co/datasets/Saif7800/customer_qa_dataset/resolve/main/train_complete.jsonl"
DBPEDIA_PARQUET = (
    "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/"
    "dbpedia_14/train/0000.parquet"
)
SQUAD_PARQUET = (
    "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/refs%2Fconvert%2Fparquet/"
    "squad_v2/train/0000.parquet"
)
BITEXT_PARQUET = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
BITEXT_GOLD = 10_000
BITEXT_TEST = 5_000
DBPEDIA_LABELS = (
    "Company",
    "EducationalInstitution",
    "Artist",
    "Athlete",
    "OfficeHolder",
    "MeanOfTransportation",
    "Building",
    "NaturalPlace",
    "Village",
    "Animal",
    "Plant",
    "Album",
    "Film",
    "WrittenWork",
)


@dataclass(frozen=True)
class LargeSpec:
    id: str
    name: str
    task: str
    hf_dataset: str
    license: str
    description: str


LARGE: tuple[LargeSpec, ...] = (
    LargeSpec(
        id="support-sentiment",
        name="Support sentiment",
        task="categorize",
        hf_dataset="Saif7800/customer_qa_dataset",
        license="cc0-1.0",
        description="Sentiment of a customer-service ticket.",
    ),
    LargeSpec(
        id="support-category",
        name="Support category",
        task="categorize",
        hf_dataset="Saif7800/customer_qa_dataset",
        license="cc0-1.0",
        description="Issue category of a customer-service ticket.",
    ),
    LargeSpec(
        id="support-intent",
        name="Support intent",
        task="route",
        hf_dataset="Saif7800/customer_qa_dataset",
        license="cc0-1.0",
        description="Intent label of a customer-service ticket.",
    ),
    LargeSpec(
        id="support-csat",
        name="Support CSAT probability",
        task="probability",
        hf_dataset="Saif7800/customer_qa_dataset",
        license="cc0-1.0",
        description="CSAT score divided by 5, as a probability.",
    ),
    LargeSpec(
        id="dbpedia-14",
        name="DBpedia 14",
        task="categorize",
        hf_dataset="fancyzhx/dbpedia_14",
        license="cc-by-sa-3.0",
        description="Fourteen-way article topic.",
    ),
    LargeSpec(
        id="squad-v2",
        name="SQuAD 2.0",
        task="extract",
        hf_dataset="rajpurkar/squad_v2",
        license="cc-by-sa-4.0",
        description="Answer span, or unanswerable.",
    ),
)


def bitext_bounds(n: int) -> dict[str, tuple[int, int]]:
    """Gold is 10,000 marketplace rows. Test is 5,000. Train keeps the rest."""
    need = BITEXT_GOLD + BITEXT_TEST
    if n < need:
        raise ValueError(f"need at least {need} Bitext rows, got {n}")
    train = n - need
    return {
        "train": (0, train),
        "test": (train, train + BITEXT_TEST),
        "gold": (train + BITEXT_TEST, n),
    }


def bitext_category_record(row: dict[str, Any], split: str, index: int, labels: list[str]) -> dict[str, Any]:
    category = str(row.get("category") or "").strip()
    instruction = str(row.get("instruction") or "").strip()
    if not category or not instruction:
        raise ValueError("Bitext row is missing category or instruction")
    prompt = _closed_prompt("Reply with exactly one label from", labels, instruction)
    return _record(
        "bitext-category",
        "categorize",
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "cdla-sharing-1.0",
        split,
        index,
        category,
        prompt,
    )


def large_by_id(dataset_id: str) -> LargeSpec:
    for spec in LARGE:
        if spec.id == dataset_id:
            return spec
    raise KeyError(dataset_id)


def split_bounds(n: int = TOTAL_ROWS) -> dict[str, tuple[int, int]]:
    if n < TOTAL_ROWS:
        raise ValueError(f"need at least {TOTAL_ROWS} rows, got {n}")
    return {"train": (0, 80_000), "test": (80_000, 90_000), "gold": (90_000, 100_000)}


def shuffled(rows: list[Any], seed: int = SPLIT_SEED) -> list[Any]:
    copied = list(rows)
    random.Random(seed).shuffle(copied)
    return copied


def reservoir_sample(rows: Iterable[Any], k: int = TOTAL_ROWS, seed: int = RESERVOIR_SEED) -> list[Any]:
    """Keep k rows from a stream. Every row in the stream has an equal chance."""
    rng = random.Random(seed)
    kept: list[Any] = []
    for index, row in enumerate(rows):
        if index < k:
            kept.append(row)
            continue
        pick = rng.randrange(index + 1)
        if pick < k:
            kept[pick] = row
    if len(kept) < k:
        raise ValueError(f"need at least {k} rows, got {len(kept)}")
    return kept


def ticket_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for turn in row.get("conversation") or []:
        if not isinstance(turn, dict):
            continue
        if str(turn.get("role") or "") != "user":
            continue
        text = str(turn.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)[:TEXT_CAP]


def compact_ticket(row: dict[str, Any]) -> dict[str, Any] | None:
    text = ticket_text(row)
    sentiment = str(row.get("sentiment") or "").strip()
    category = str(row.get("category") or "").strip()
    intent = str(row.get("intent") or "").strip()
    try:
        csat = int(row.get("csat"))
    except (TypeError, ValueError):
        return None
    if not text or not sentiment or not category or not intent or csat < 1 or csat > 5:
        return None
    return {
        "text": text,
        "sentiment": sentiment,
        "category": category,
        "intent": intent,
        "csat": csat,
    }


def format_csat(csat: int) -> str:
    return f"{csat / 5:.3f}"


def _record(
    dataset_id: str,
    task: str,
    source: str,
    license_name: str,
    split: str,
    index: int,
    reference: str,
    prompt: str,
) -> dict[str, Any]:
    return {
        "id": f"{dataset_id}-{split}-{index}",
        "task": task,
        "split": split,
        "source": source,
        "license": license_name,
        "reference": reference,
        "messages": [{"role": "user", "content": prompt}],
    }


def _closed_prompt(instruction: str, labels: list[str], text: str) -> str:
    return f"{instruction}: {', '.join(labels)}.\n\n{text}"


def support_row_to_record(
    dataset_id: str,
    task: str,
    ticket: dict[str, Any],
    split: str,
    index: int,
    *,
    labels: list[str],
) -> dict[str, Any]:
    text = str(ticket["text"])
    if dataset_id == "support-sentiment":
        reference = str(ticket["sentiment"])
        prompt = _closed_prompt("Reply with exactly one sentiment label from", labels, text)
    elif dataset_id == "support-category":
        reference = str(ticket["category"])
        prompt = _closed_prompt("Reply with exactly one category from", labels, text)
    elif dataset_id == "support-intent":
        reference = str(ticket["intent"])
        prompt = _closed_prompt("Reply with exactly one intent label from", labels, text)
    elif dataset_id == "support-csat":
        reference = format_csat(int(ticket["csat"]))
        prompt = (
            f"Reply with only the probability that the customer is satisfied, a number from 0 to 1.\n\n{text}"
        )
    else:
        raise ValueError(dataset_id)
    spec = large_by_id(dataset_id)
    return _record(dataset_id, task, spec.hf_dataset, spec.license, split, index, reference, prompt)


def dbpedia_reference(value: Any) -> str:
    if isinstance(value, str) and value in DBPEDIA_LABELS:
        return value
    return DBPEDIA_LABELS[int(value)]


def dbpedia_record(row: dict[str, Any], split: str, index: int) -> dict[str, Any]:
    reference = dbpedia_reference(row["label"])
    title = str(row.get("title") or "").strip()
    content = str(row.get("content") or "").strip()[:TEXT_CAP]
    prompt = _closed_prompt(
        "Reply with exactly one label from",
        list(DBPEDIA_LABELS),
        f"{title}\n\n{content}".strip(),
    )
    return _record(
        "dbpedia-14",
        "categorize",
        "fancyzhx/dbpedia_14",
        "cc-by-sa-3.0",
        split,
        index,
        reference,
        prompt,
    )


def squad_answer(answers: Any) -> str:
    texts: list[Any] = []
    if isinstance(answers, dict):
        texts = list(answers.get("text") or [])
    elif isinstance(answers, (list, tuple)) and answers and isinstance(answers[0], dict):
        texts = [item.get("text") for item in answers if item.get("text")]
    cleaned = [str(text).strip() for text in texts if str(text).strip()]
    return cleaned[0] if cleaned else "unanswerable"


def squad_record(row: dict[str, Any], split: str, index: int) -> dict[str, Any]:
    context = str(row.get("context") or "").strip()
    question = str(row.get("question") or "").strip()
    reference = squad_answer(row.get("answers"))
    prompt = (
        "Answer with the shortest span from the context. "
        "If the context does not contain the answer, reply with exactly: unanswerable.\n\n"
        f"Context: {context}\n\nQuestion: {question}"
    )
    return _record(
        "squad-v2",
        "extract",
        "rajpurkar/squad_v2",
        "cc-by-sa-4.0",
        split,
        index,
        reference,
        prompt,
    )


def _sources(root: Path | None) -> Path:
    path = ensure_data_layout(root or data_root()) / "datasets" / "_sources"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"reuse {dest.name}", flush=True)
        return
    print(f"download {dest.name}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    timeout = httpx.Timeout(30.0, read=600.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
    tmp.replace(dest)


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def load_tickets(root: Path | None = None) -> list[dict[str, Any]]:
    dest = _sources(root) / "support-100k.jsonl"
    if _count_lines(dest) >= TOTAL_ROWS:
        print("reuse support-100k.jsonl", flush=True)
    else:
        print("stream customer tickets", flush=True)
        kept = 0
        timeout = httpx.Timeout(30.0, read=600.0)
        with dest.open("w", encoding="utf-8") as handle:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                with client.stream("GET", SUPPORT_URL) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        compact = compact_ticket(json.loads(line))
                        if compact is None:
                            continue
                        handle.write(json.dumps(compact, ensure_ascii=False) + "\n")
                        kept += 1
                        if kept % 10_000 == 0:
                            print(f"  tickets {kept}", flush=True)
                        if kept >= TOTAL_ROWS:
                            break
        if kept < TOTAL_ROWS:
            raise RuntimeError(f"customer tickets kept {kept}, need {TOTAL_ROWS}")
    rows: list[dict[str, Any]] = []
    with dest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= TOTAL_ROWS:
                break
    if len(rows) < TOTAL_ROWS:
        raise RuntimeError(f"ticket cache has {len(rows)} rows")
    return rows[:TOTAL_ROWS]


def _iter_parquet(path: Path, columns: list[str]) -> Any:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=20_000, columns=columns):
        yield from batch.to_pylist()


def _parquet_rows(
    url: str,
    filename: str,
    columns: list[str],
    root: Path | None,
    *,
    sample: str,
) -> list[dict[str, Any]]:
    dest = _sources(root) / filename
    _download(url, dest)
    stream = _iter_parquet(dest, columns)
    if sample == "prefix":
        rows: list[dict[str, Any]] = []
        for row in stream:
            rows.append(row)
            if len(rows) >= TOTAL_ROWS:
                break
        if len(rows) < TOTAL_ROWS:
            raise RuntimeError(f"{filename} has {len(rows)} rows, need {TOTAL_ROWS}")
        return rows
    if sample == "reservoir":
        return reservoir_sample(stream)
    raise ValueError(sample)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")


def _manifest(spec: LargeSpec, counts: dict[str, int], sample: str, root: Path | None) -> dict[str, Any]:
    payload = {
        "id": spec.id,
        "name": spec.name,
        "task": spec.task,
        "source": spec.hf_dataset,
        "license": spec.license,
        "rows": TOTAL_ROWS,
        "split": "80/10/10",
        "shuffle_seed": SPLIT_SEED,
        "sample": sample,
        "counts": counts,
    }
    dest = dataset_dir(spec.id, root) / "manifest.json"
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _built(spec: LargeSpec, root: Path | None) -> bool:
    path = dataset_dir(spec.id, root) / "manifest.json"
    if not path.exists():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    counts = payload.get("counts") or {}
    return (
        payload.get("shuffle_seed") == SPLIT_SEED
        and all(counts.get(name) == size for name, size in SPLIT_SIZES.items())
        and all(split_path(spec.id, name, root).exists() for name in SPLIT_SIZES)
    )


def _emit(
    spec: LargeSpec,
    records_by_split: dict[str, list[dict[str, Any]]],
    sample: str,
    root: Path | None,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    dest = dataset_dir(spec.id, root)
    for name, records in records_by_split.items():
        _write_jsonl(dest / f"{name}.jsonl", records)
        counts[name] = len(records)
        print(f"  {spec.id} {name} {len(records)}", flush=True)
    return _manifest(spec, counts, sample, root)


def _slices(rows: list[Any]) -> dict[str, list[Any]]:
    bounds = split_bounds(len(rows))
    return {name: rows[start:stop] for name, (start, stop) in bounds.items()}


def build_support(root: Path | None = None) -> list[dict[str, Any]]:
    specs = [spec for spec in LARGE if spec.hf_dataset == "Saif7800/customer_qa_dataset"]
    if all(_built(spec, root) for spec in specs):
        print("support sets already built", flush=True)
        return [
            json.loads((dataset_dir(spec.id, root) / "manifest.json").read_text(encoding="utf-8"))
            for spec in specs
        ]
    tickets = load_tickets(root)
    groups = _slices(shuffled(tickets))
    labels = {
        "support-sentiment": sorted({row["sentiment"] for row in tickets}),
        "support-category": sorted({row["category"] for row in tickets}),
        "support-intent": sorted({row["intent"] for row in tickets}),
        "support-csat": [],
    }
    manifests = []
    for spec in specs:
        by_split: dict[str, list[dict[str, Any]]] = {}
        for split, group in groups.items():
            by_split[split] = [
                support_row_to_record(
                    spec.id,
                    spec.task,
                    ticket,
                    split,
                    index,
                    labels=labels[spec.id],
                )
                for index, ticket in enumerate(group)
            ]
        manifests.append(_emit(spec, by_split, "prefix", root))
    return manifests


def build_dbpedia(root: Path | None = None) -> dict[str, Any]:
    spec = large_by_id("dbpedia-14")
    if _built(spec, root):
        print("dbpedia-14 already built", flush=True)
        return json.loads((dataset_dir(spec.id, root) / "manifest.json").read_text(encoding="utf-8"))
    rows = _parquet_rows(
        DBPEDIA_PARQUET,
        "dbpedia_14-train.parquet",
        ["label", "title", "content"],
        root,
        sample="reservoir",
    )
    by_split = {
        split: [dbpedia_record(row, split, index) for index, row in enumerate(group)]
        for split, group in _slices(shuffled(rows)).items()
    }
    return _emit(spec, by_split, "reservoir", root)


def build_squad(root: Path | None = None) -> dict[str, Any]:
    spec = large_by_id("squad-v2")
    if _built(spec, root):
        print("squad-v2 already built", flush=True)
        return json.loads((dataset_dir(spec.id, root) / "manifest.json").read_text(encoding="utf-8"))
    rows = _parquet_rows(
        SQUAD_PARQUET,
        "squad_v2-train.parquet",
        ["context", "question", "answers"],
        root,
        sample="prefix",
    )
    by_split = {
        split: [squad_record(row, split, index) for index, row in enumerate(group)]
        for split, group in _slices(shuffled(rows)).items()
    }
    return _emit(spec, by_split, "prefix", root)


def drop_train_overlap(by_split: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Remove test and gold rows whose prompt also appears in train. Bitext repeats instructions across rows, so a
    model fitted on train would otherwise be scored on prompts it has seen. Ids keep their original index."""
    seen = {prompt_key(str(record["messages"][0]["content"])) for record in by_split["train"]}
    dropped: dict[str, int] = {}
    for name in ("test", "gold"):
        kept = [
            record
            for record in by_split[name]
            if prompt_key(str(record["messages"][0]["content"])) not in seen
        ]
        dropped[name] = len(by_split[name]) - len(kept)
        by_split[name] = kept
    return dropped


def build_bitext(root: Path | None = None) -> dict[str, Any]:
    """Download the Bitext customer-support set. Do not invent rows."""
    spec = LargeSpec(
        id="bitext-category",
        name="Bitext support category",
        task="categorize",
        hf_dataset="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        license="cdla-sharing-1.0",
        description="Customer instruction classified into one of 11 Bitext support categories.",
    )
    dest = dataset_dir(spec.id, root) / "manifest.json"
    if dest.exists():
        payload = json.loads(dest.read_text(encoding="utf-8"))
        counts = payload.get("counts") or {}
        if payload.get("dedup") == "train" and counts.get("gold"):
            print("bitext-category already built", flush=True)
            return payload
    parquet = _sources(root) / "bitext-customer-support.parquet"
    _download(BITEXT_PARQUET, parquet)
    rows = [
        row
        for row in _iter_parquet(parquet, ["instruction", "category"])
        if str(row.get("category") or "").strip() and str(row.get("instruction") or "").strip()
    ]
    labels = sorted({str(row["category"]).strip() for row in rows})
    if not labels or len(labels) > 16:
        raise RuntimeError(f"Bitext categories must be 1 to 16, got {len(labels)}")
    ordered = shuffled(rows)
    groups = {name: ordered[start:stop] for name, (start, stop) in bitext_bounds(len(ordered)).items()}
    by_split = {
        split: [bitext_category_record(row, split, index, labels) for index, row in enumerate(group)]
        for split, group in groups.items()
    }
    dropped = drop_train_overlap(by_split)
    counts: dict[str, int] = {}
    out = dataset_dir(spec.id, root)
    for name, records in by_split.items():
        _write_jsonl(out / f"{name}.jsonl", records)
        counts[name] = len(records)
        print(f"  {spec.id} {name} {len(records)}", flush=True)
    payload = {
        "id": spec.id,
        "name": spec.name,
        "task": spec.task,
        "source": spec.hf_dataset,
        "license": spec.license,
        "rows": len(ordered),
        "split": f"train {counts['train']} / test {counts['test']} / gold {counts['gold']}",
        "dedup": "train",
        "dropped_overlap": dropped,
        "shuffle_seed": SPLIT_SEED,
        "sample": "marketplace",
        "labels": labels,
        "counts": counts,
    }
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def build_large(root: Path | None = None) -> list[dict[str, Any]]:
    manifests = build_support(root)
    manifests.append(build_dbpedia(root))
    manifests.append(build_squad(root))
    manifests.append(build_bitext(root))
    return manifests


def score_large(root: Path | None = None) -> list[dict[str, Any]]:
    from dgx_lab.catalog import list_models
    from dgx_lab.pipeline import run_pipeline

    # Oracle and baseline never call the model; any catalog card satisfies the run record.
    models = list_models(lab_root=root)
    if not models:
        raise ValueError("No model cards in configs/models")
    model_id = str(models[0]["id"])
    results = []
    for spec in LARGE:
        for runner in ("oracle", "baseline"):
            print(f"score {spec.id} {runner}", flush=True)
            result = run_pipeline(
                model_id=model_id,
                dataset_id=spec.id,
                split="gold",
                runner=runner,
                root=root,
            )
            metrics = result["metrics"]
            summary = {
                "dataset_id": spec.id,
                "task": spec.task,
                "runner": runner,
                "run_id": result["run_id"],
                "status": result["status"],
                "n": metrics.get("n"),
                "primary": metrics.get("primary"),
                "primary_value": metrics.get("primary_value"),
                "success_rate": metrics.get("success_rate"),
            }
            print(
                f"  {summary['status']} {summary['primary']}={summary['primary_value']} n={summary['n']}",
                flush=True,
            )
            results.append(summary)
    return results


def main() -> None:
    build_large()
    score_large()


if __name__ == "__main__":
    main()
