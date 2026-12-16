# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Vision-to-text compound experiments built on the lab's local vLLM and pipeline services."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import mimetypes
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from dgx_lab import host
from dgx_lab.catalog import model_by_id
from dgx_lab.jobs import Job, JobCancelled, get_job, submit
from dgx_lab.libraries import library_for_task, require_library
from dgx_lab.paths import assert_under, data_root, ensure_data_layout
from dgx_lab.pipeline import predict, resolve_runner, run_pipeline
from dgx_lab.runtime import parse_image_pin
from dgx_lab.settings import model_params, resolve_settings
from dgx_lab.tracking import write_json

TASKS = {"categorize", "route", "extract", "summarize", "probability", "instruct", "toolcall", "decide"}
LABEL_TASKS = {"categorize", "route"}
SPLITS = ("train", "test", "gold")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DEFAULT_VISION_PROMPT = "Inspect the image and return a JSON object describing the observable state. Do not infer facts that are not visible."
DEFAULT_DOWNSTREAM_PROMPT = "Use this visual state to answer the task:\n{state}"
VISION_MAX_TOKENS = 1024
# vLLM batches concurrent requests; one at a time leaves most of the GPU idle.
VISION_CONCURRENCY = 8
# Vision-language models such as Qwen2.5-VL spend one token per 28x28 patch. About 1M pixels is 1280 image tokens, which leaves room in the
# 8192-token context for the prompt and the answer. The processor's own cap (12.8M pixels) does not fit.
MAX_IMAGE_PIXELS = 1280 * 28 * 28
_FINISHED = {"interrupted", "cancelled", "failed", "succeeded"}
_RUN_SUMMARY = ("model_id", "task", "dataset_id", "status", "run_id", "error")


def _local_model_url() -> str:
    value = os.environ.get("DGX_LAB_MODEL_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    host = (urlsplit(value).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("image content may only be sent to the loopback model endpoint")
    return value


def _api_token() -> str:
    token = os.environ.get("DGX_LAB_API_TOKEN", "")
    if not token:
        raise ValueError("DGX_LAB_API_TOKEN is required for vision inference")
    return token


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_path(experiment_id: str, root: Path | None = None) -> Path:
    if not ID_RE.fullmatch(experiment_id):
        raise ValueError(f"invalid vision experiment id: {experiment_id!r}")
    lab = ensure_data_layout(root or data_root())
    return lab / "vision-experiments" / experiment_id


def _smoke_path(model_id: str, root: Path) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", model_id)
    return root / "vision-smoke" / f"{safe}.json"


def read_smoke(model_id: str, root: Path | None = None) -> dict[str, Any]:
    try:
        data = json.loads(_smoke_path(model_id, root or data_root()).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def smoke_passed(model_id: str, revision: str | None, root: Path | None = None) -> bool:
    """The recorded smoke passed for this model revision on the image the server would start now."""
    from dgx_lab.model_server import _configured_image

    image = _configured_image()
    try:
        _, digest = parse_image_pin(image)
    except ValueError:
        return False
    smoke = read_smoke(model_id, root)
    return (
        smoke.get("status") == "passed"
        and smoke.get("platform") == host.host_platform()
        and smoke.get("model_revision") == revision
        and smoke.get("image") == image
        and smoke.get("image_digest") == digest
    )


def smoke_status(model_id: str, root: Path | None = None) -> dict[str, Any]:
    """The smoke record, with ``stale`` when the model revision or vLLM image changed since it passed."""
    smoke = read_smoke(model_id, root)
    if not smoke:
        return {"model_id": model_id, "status": "not_run"}
    if smoke.get("status") == "passed":
        card = model_by_id(model_id, lab_root=root or data_root())
        if not smoke_passed(model_id, card.get("revision"), root):
            return {**smoke, "status": "stale"}
    return smoke


def _response_format(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Constrain the vision answer to JSON so no row is lost to prose or code fences."""
    if schema:
        return {"type": "json_schema", "json_schema": {"name": "state", "schema": schema}}
    return {"type": "json_object"}


def run_vision_smoke(job: Job, model_id: str, image_path: str, root: Path | None = None) -> dict[str, Any]:
    """Send one lab-local image through the pinned serving image and persist the gate result."""
    lab = ensure_data_layout(root or data_root())
    card = model_by_id(model_id, lab_root=lab)
    if card.get("modality") != "vision" or not card.get("installed"):
        raise ValueError("smoke test requires downloaded weights for a vision model")
    if host.host_platform() not in {"linux/arm64", "linux/amd64"}:
        raise ValueError("the vision smoke gate needs a linux/arm64 or linux/amd64 host with an NVIDIA GPU")
    image_file = Path(image_path).expanduser().resolve()
    assert_under(image_file, lab)
    image_bytes, mime = _image_bytes(str(image_file), source_root=lab)
    from dgx_lab.model_server import _configured_image, model_server_status, swap_model

    target = _smoke_path(model_id, lab)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if model_server_status().get("model_id") != model_id:
            swap_model(model_id, job, _allow_unverified_vision=True)
        with httpx.Client() as client:
            raw = _call_vision(
                image=image_bytes,
                mime=mime,
                prompt=DEFAULT_VISION_PROMPT,
                model=str(card.get("served_name") or model_id),
                base_url=_local_model_url(),
                token=_api_token(),
                client=client,
                response_format=_response_format(None),
            )
        if not raw.strip():
            raise ValueError("multimodal endpoint returned an empty response")
        if _parse_state(raw) is None:
            raise ValueError(
                "multimodal endpoint did not return a JSON object or array for the state smoke prompt"
            )
        serving = model_server_status().get("serving_record") or {}
        runtime_image = str(serving.get("image") or "")
        _, digest = parse_image_pin(runtime_image)
        if runtime_image != _configured_image() or digest != serving.get("image_digest"):
            raise ValueError("the multimodal smoke requires the project's digest-pinned vLLM image")
        result = {
            "model_id": model_id,
            "model_revision": card.get("revision"),
            "image_digest": digest,
            "image": runtime_image,
            "platform": host.host_platform(),
            "sample_sha256": _sha(image_bytes),
            "status": "passed",
            "response_sha256": _sha(raw.encode()),
            "tested_at": _now(),
        }
        write_json(target, result)
        return result
    except Exception as exc:
        write_json(
            target,
            {
                "model_id": model_id,
                "model_revision": card.get("revision"),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "tested_at": _now(),
            },
        )
        raise


def _write_line(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _sniff_mime(data: bytes, fallback: str = "image/jpeg") -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return fallback


def _image_bytes(value: Any, *, source_root: Path | None = None) -> tuple[bytes, str]:
    """The source file's bytes and type. ``value`` may be a path, an HF image dict, a PIL image or a loader."""
    if callable(value) and not hasattr(value, "save"):
        value = value()
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            data = value["bytes"]
            if isinstance(data, str):
                data = base64.b64decode(data)
            data = bytes(data)
            return data, str(value.get("mime_type") or _sniff_mime(data))
        value = value.get("path")
    if hasattr(value, "save"):
        buffer = BytesIO()
        value.save(buffer, format="PNG")
        return buffer.getvalue(), "image/png"
    path = Path(str(value or "")).expanduser()
    if not path.is_absolute() and source_root is not None:
        path = source_root / path
    resolved = path.resolve()
    if source_root is not None:
        assert_under(resolved, source_root)
    if not resolved.is_file() or resolved.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"not a supported image file: {resolved}")
    data = resolved.read_bytes()
    return data, _sniff_mime(data, mimetypes.guess_type(resolved.name)[0] or "image/jpeg")


def _fit_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """Downscale an image whose patches would not fit the context; smaller images are sent untouched."""
    try:
        from PIL import Image
    except ImportError:
        return data, mime
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        if width * height <= MAX_IMAGE_PIXELS:
            return data, mime
        scale = (MAX_IMAGE_PIXELS / (width * height)) ** 0.5
        size = (max(28, int(width * scale)), max(28, int(height * scale)))
        resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    buffer = BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue(), "image/jpeg"


def _split_sample_seed(seed: int, split: str) -> int:
    return seed * 31 + SPLITS.index(split)


def _sample_indices(labels: list[str | None], limit: int | None, seed: int) -> list[int]:
    """A seeded ``limit``-row sample that keeps every label while the limit allows, in source order.

    Each label gets one row, then the rest in proportion to its size. Source order, often grouped by
    class, never decides which rows are kept.
    """
    if limit is None or limit >= len(labels):
        return list(range(len(labels)))
    rng = random.Random(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups["" if label is None else label].append(index)
    order = sorted(groups)
    for label in order:
        rng.shuffle(groups[label])
    if limit < len(order):
        return sorted(groups[label][0] for label in rng.sample(order, limit))
    room = {label: len(groups[label]) - 1 for label in order}
    spare, pool = limit - len(order), sum(room.values())
    shares = {label: spare * room[label] / pool if pool else 0.0 for label in order}
    quota = {label: 1 + int(shares[label]) for label in order}
    by_remainder = sorted(order, key=lambda label: shares[label] - int(shares[label]), reverse=True)
    for label in by_remainder[: limit - sum(quota.values())]:
        quota[label] += 1
    return sorted(index for label in order for index in groups[label][: quota[label]])


def _hf_image(data: Any, index: int, field: str) -> Any:
    return data[index][field]


def _hf_rows(source: dict[str, Any], limit: int | None, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Rows of each mapped split. The splits are downloaded once into the HF cache; images load when sent."""
    try:
        from datasets import Image, load_dataset
    except ImportError as exc:
        raise ValueError(
            "Hugging Face image ingestion requires the optional vision dependencies; install with `uv sync --extra vision`."
        ) from exc
    dataset_id = str(source.get("dataset") or "").strip()
    if "/" not in dataset_id:
        raise ValueError("Hugging Face source dataset must be an org/name repository")
    split_map = source.get("splits") or {}
    if set(split_map) != set(SPLITS) or len(set(split_map.values())) != len(SPLITS):
        raise ValueError("Hugging Face source needs distinct train, test, and gold split names")
    image_field = str(source.get("image_field") or "image")
    reference_field = source.get("reference_field")
    output: dict[str, list[dict[str, Any]]] = {}
    for target_split in SPLITS:
        kwargs: dict[str, Any] = {
            "path": dataset_id,
            "split": split_map[target_split],
            "token": os.environ.get("HF_TOKEN") or None,
        }
        if source.get("config"):
            kwargs["name"] = source["config"]
        data = load_dataset(**kwargs)
        columns = set(data.column_names)
        if image_field not in columns:
            raise ValueError(
                f"Hugging Face split {split_map[target_split]!r} has no image field {image_field!r}"
            )
        if reference_field and reference_field not in columns:
            raise ValueError(
                f"Hugging Face split {split_map[target_split]!r} has no reference field {reference_field!r}"
            )
        if isinstance(data.features.get(image_field), Image):
            # The stored bytes: no decode and PNG re-encode, and the SHA-256 is of the original file.
            data = data.cast_column(image_field, Image(decode=False))
        labels: list[str | None] = [None] * len(data)
        if reference_field:
            names = getattr(data.features.get(reference_field), "int2str", None)
            # ClassLabel marks unlabeled rows (often the whole test split) with -1.
            labels = [
                None if value is None or (names and value < 0) else str(names(value) if names else value)
                for value in data[reference_field]
            ]
        id_field = next((name for name in ("id", "image_id") if name in columns), None)
        ids = list(data[id_field]) if id_field else None
        output[target_split] = [
            {
                "image": partial(_hf_image, data, index, image_field),
                "reference": labels[index],
                "source_ref": f"hf:{dataset_id}:{split_map[target_split]}:{ids[index] if ids else index}",
                "split": target_split,
            }
            for index in _sample_indices(labels, limit, _split_sample_seed(seed, target_split))
        ]
    return output


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() == ".jsonl":
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("each manifest line must be a JSON object")
                out.append(item)
        return out
    raise ValueError("local manifest must be a .csv or .jsonl file")


def _local_rows(
    source: dict[str, Any], seed: int, limit: int | None, root: Path
) -> dict[str, list[dict[str, Any]]]:
    directory = Path(str(source.get("path") or "")).expanduser().resolve()
    assert_under(directory, root)
    if not directory.is_dir():
        raise ValueError("local image source must be an existing directory")
    manifest_value = source.get("manifest")
    if manifest_value:
        manifest = Path(str(manifest_value)).expanduser()
        if not manifest.is_absolute():
            manifest = directory / manifest
        manifest = manifest.resolve()
    else:
        manifest = directory / "manifest.jsonl"
    if manifest.exists():
        assert_under(manifest, directory)
        items = _read_manifest(manifest)
    else:
        items = [
            {"image": path.relative_to(directory).as_posix()}
            for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
    if not items:
        raise ValueError("local image source contains no image records")
    source_rows: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        image_ref = str(item.get("image") or item.get("image_path") or "")
        if not image_ref:
            raise ValueError(f"local manifest row {index + 1} needs an image field")
        explicit_split = str(item.get("split") or "").lower()
        if explicit_split and explicit_split not in SPLITS:
            raise ValueError(f"local manifest row {index + 1} has unknown split {explicit_split!r}")
        reference = item.get("reference", item.get("label"))
        source_rows.append(
            {
                "image": image_ref,
                "reference": reference if str(reference or "").strip() else None,
                "source_ref": image_ref,
                "split": explicit_split or None,
            }
        )
    if all(item["split"] for item in source_rows):
        grouped = {split: [row for row in source_rows if row["split"] == split] for split in SPLITS}
    else:
        if any(item["split"] for item in source_rows):
            raise ValueError("local manifest must provide split for every row or none of them")
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in source_rows:
            by_label[str(item.get("reference") or "")].append(item)
        grouped = {split: [] for split in SPLITS}
        rng = random.Random(seed)
        for label in sorted(by_label):
            values = list(by_label[label])
            rng.shuffle(values)
            n = len(values)
            n_test = max(1, round(n * 0.1)) if n >= 3 else 0
            n_gold = max(1, round(n * 0.1)) if n >= 4 else 0
            n_train = n - n_test - n_gold
            if n_train < 1:
                n_train, n_test, n_gold = 1, max(0, n - 1), 0
            grouped["train"].extend(values[:n_train])
            grouped["test"].extend(values[n_train : n_train + n_test])
            grouped["gold"].extend(values[n_train + n_test : n_train + n_test + n_gold])
    for target in SPLITS:
        rows = grouped[target]
        keep = _sample_indices([row["reference"] for row in rows], limit, _split_sample_seed(seed, target))
        grouped[target] = [rows[index] for index in keep]
    return grouped


def _source_rows(
    source: dict[str, Any], seed: int, limit: int | None, root: Path
) -> tuple[dict[str, list[dict[str, Any]]], Path | None]:
    kind = source.get("kind")
    if kind == "huggingface":
        return _hf_rows(source, limit, seed), None
    if kind == "local":
        return _local_rows(source, seed, limit, root), Path(str(source["path"])).expanduser().resolve()
    raise ValueError("source.kind must be 'huggingface' or 'local'")


def _state_text(state: Any, raw: str) -> str:
    if state is None:
        return raw.strip()
    if isinstance(state, dict):
        return "\n".join(
            f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value}"
            for key, value in sorted(state.items())
        )
    return json.dumps(state, ensure_ascii=False, sort_keys=True)


def _parse_state(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _call_vision(
    *,
    image: bytes,
    mime: str,
    prompt: str,
    model: str,
    base_url: str,
    token: str,
    client: httpx.Client,
    response_format: dict[str, Any] | None = None,
) -> str:
    image, mime = _fit_image(image, mime)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": VISION_MAX_TOKENS,
    }
    if response_format:
        payload["response_format"] = response_format
    response = client.post(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=300.0,
    )
    response.raise_for_status()
    body = response.json()
    return str(body["choices"][0]["message"].get("content") or "")


def _map_ordered(
    fn: Callable[[Any], Any], items: Iterable[Any], *, workers: int, cancel_check: Callable[[], None]
) -> Iterator[Any]:
    """``fn`` over ``items`` with up to ``workers`` calls in flight, yielded in input order.

    A cancel drops the queued calls; the few in flight finish so the server is idle afterwards.
    """
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="vision") as pool:
        futures = [pool.submit(fn, item) for item in items]
        try:
            for future in futures:
                while True:
                    cancel_check()
                    try:
                        yield future.result(timeout=0.5)
                        break
                    except TimeoutError:
                        continue
        finally:
            for future in futures:
                future.cancel()


def _describe(
    item: dict[str, Any], *, row_id: str, split: str, source_root: Path | None, call: Callable[..., str]
) -> dict[str, Any]:
    """One image to one state row. Errors stay on the row so the batch continues."""
    try:
        image, mime = _image_bytes(item["image"], source_root=source_root)
        raw = call(image=image, mime=mime)
        state = _parse_state(raw)
        return {
            "id": row_id,
            "split": split,
            "image_ref": str(item["source_ref"]),
            "image_sha256": _sha(image),
            "state": state,
            "state_text": _state_text(state, raw),
            "raw_output": raw,
            "reference": item.get("reference"),
            "status": "succeeded" if state is not None else "parse_failed",
        }
    except Exception as exc:  # noqa: BLE001 - save a row error and continue the batch
        return {
            "id": row_id,
            "split": split,
            "image_ref": str(item.get("source_ref") or ""),
            "image_sha256": None,
            "state": None,
            "state_text": "",
            "raw_output": "",
            "reference": item.get("reference"),
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _has_reference(row: dict[str, Any]) -> bool:
    return row.get("reference") is not None and bool(str(row["reference"]).strip())


def _label_names(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({str(row["reference"]).strip() for row in rows if _has_reference(row)})


def _downstream_text(template: str, state_text: str, task: str, labels: list[str]) -> str:
    prompt = template.replace("{state}", state_text)
    if task in LABEL_TASKS and labels:
        prompt += "\nChoose exactly one of these labels: " + ", ".join(labels)
    return prompt


def _predict_unlabeled(
    *,
    rows: list[dict[str, Any]],
    task: str,
    model_id: str,
    model: dict[str, Any],
    dataset_id: str,
    downstream_prompt: str,
    labels: list[str],
    root: Path,
    base_url: str,
    token: str,
    cancel_check: Callable[[], None] = lambda: None,
) -> list[dict[str, Any]]:
    """Answers for successful rows with no reference, with the model's saved settings, as a scored run would."""
    pending = [row for row in rows if row.get("status") == "succeeded" and not _has_reference(row)]
    if not pending:
        return []
    settings = resolve_settings(model, runner="endpoint", task=task)
    generation = settings["generation"]
    with httpx.Client(timeout=120.0) as client:

        def answer(row: dict[str, Any]) -> dict[str, Any]:
            output = predict(
                "endpoint",
                {
                    "task": task,
                    "messages": [
                        {
                            "role": "user",
                            "content": _downstream_text(
                                downstream_prompt, str(row["state_text"]), task, labels
                            ),
                        }
                    ],
                },
                dataset_id=dataset_id,
                model=str(model.get("served_name") or model_id),
                root=root,
                base_url=base_url,
                token=token,
                max_tokens=int(generation.get("max_tokens") or 512),
                strip_reasoning=True,
                client=client,
                generation=model_params(generation),
                system_prompt=settings.get("system_prompt") or None,
            )
            return {"record_id": row["id"], "prediction": output[0], "elapsed_s": output[1]}

        return list(
            _map_ordered(
                answer, pending, workers=int(generation.get("concurrency") or 1), cancel_check=cancel_check
            )
        )


def _make_child_dataset(
    *,
    experiment_id: str,
    task: str,
    rows: dict[str, list[dict[str, Any]]],
    downstream_prompt: str,
    root: Path,
    license_name: str,
    eval_split: str,
) -> tuple[str, bool]:
    suffix = hashlib.sha256(experiment_id.encode()).hexdigest()[:10]
    dataset_id = f"vision-{suffix}-{task}"[:64]
    directory = ensure_data_layout(root) / "datasets" / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    has_eval_labels = False
    label_names = _label_names(rows.get("train", []))
    counts: dict[str, int] = {}
    for split in SPLITS:
        count = 0
        with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for state_row in rows.get(split, []):
                if state_row.get("status") != "succeeded" or not _has_reference(state_row):
                    continue
                record = {
                    "id": f"{dataset_id}-{split}-{count}",
                    "task": task,
                    "split": split,
                    "source": f"vision-experiment:{experiment_id}",
                    "license": license_name,
                    "reference": str(state_row["reference"]),
                    "messages": [
                        {
                            "role": "user",
                            "content": _downstream_text(
                                downstream_prompt, str(state_row["state_text"]), task, label_names
                            ),
                        }
                    ],
                    "fields": {
                        "state": state_row.get("state"),
                        "state_text": state_row["state_text"],
                        "image_ref": state_row["image_ref"],
                        "image_sha256": state_row["image_sha256"],
                    },
                }
                _write_line(handle, record)
                count += 1
                if split == eval_split:
                    has_eval_labels = True
        counts[split] = count
    card = {
        "id": dataset_id,
        "name": f"Vision state · {task} · {experiment_id[-8:]}",
        "task": task,
        "license": license_name,
        "source": f"vision-experiment:{experiment_id}",
        "local_dir": str(directory),
        "rows": sum(counts.values()),
        "splits": counts,
        "evaluation_split": eval_split,
        "prediction_only": not has_eval_labels,
    }
    (directory / "card.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return dataset_id, has_eval_labels


def _downstream_status(result: dict[str, Any]) -> str:
    """Keep KPI gate failures visible in the compound result summary."""
    return "failed_kpi" if result.get("status") == "failed_kpi" else "scored"


def _state_warnings(states: dict[str, list[dict[str, Any]]], tasks: list[str], eval_split: str) -> list[str]:
    """What makes the scores misleading, said before anyone reads them."""
    warnings = []
    total = sum(map(len, states.values()))
    unusable = sum(row["status"] != "succeeded" for rows in states.values() for row in rows)
    if unusable:
        warnings.append(
            f"{unusable} of {total} images gave no usable state; they are left out of every dataset"
        )
    if set(tasks) & LABEL_TASKS:
        labels = _label_names([row for row in states[eval_split] if row["status"] == "succeeded"])
        if len(labels) == 1:
            warnings.append(
                f"the {eval_split} split has one label ({labels[0]}), so accuracy cannot show whether the states tell classes apart"
            )
    return warnings


def run_compound(job: Job, config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    lab = ensure_data_layout(root or data_root())
    experiment_id = job.id
    directory = _record_path(experiment_id, lab)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "id": experiment_id,
        "name": config["name"],
        "status": "running",
        "created_at": _now(),
        "config": config,
        "progress": {"phase": "preparing", "done": 0, "total": 0},
        "dataset_ids": [],
        "runs": [],
        "warnings": [],
    }

    def save(**changes: Any) -> None:
        record.update(changes)
        write_json(directory / "experiment.json", record)

    save()
    try:
        source_rows, source_root = _source_rows(
            config["source"], int(config.get("seed", 1)), config.get("limit"), lab
        )
        vision_card = model_by_id(config["vision_model_id"], lab_root=lab)
        if vision_card.get("modality") != "vision":
            raise ValueError(f"{config['vision_model_id']} is not a vision model")
        if not vision_card.get("installed"):
            raise ValueError(f"{config['vision_model_id']} weights are not downloaded")
        if not smoke_passed(config["vision_model_id"], vision_card.get("revision"), lab):
            raise ValueError(
                "run the multimodal smoke test with the current model revision and vLLM image before starting a compound experiment"
            )
        from dgx_lab.model_server import model_server_status, swap_model

        total = sum(map(len, source_rows.values()))
        job.progress(0, total, "starting vision model")
        if model_server_status().get("model_id") != config["vision_model_id"]:
            swap_model(config["vision_model_id"], job)
        base_url = _local_model_url()
        token = _api_token()
        stage_prompt = str(config.get("vision_prompt") or DEFAULT_VISION_PROMPT)
        schema = config.get("state_schema") or None
        all_states: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
        done = 0
        save(progress={"phase": "vision_generation", "done": 0, "total": total})
        with httpx.Client(limits=httpx.Limits(max_connections=VISION_CONCURRENCY)) as client:
            call = partial(
                _call_vision,
                prompt=stage_prompt,
                model=str(vision_card.get("served_name") or vision_card["id"]),
                base_url=base_url,
                token=token,
                client=client,
                response_format=_response_format(schema),
            )
            for split in SPLITS:
                with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
                    describe = [
                        partial(
                            _describe,
                            item,
                            row_id=f"{experiment_id}-{split}-{index}",
                            split=split,
                            source_root=source_root,
                            call=call,
                        )
                        for index, item in enumerate(source_rows[split])
                    ]
                    for row in _map_ordered(
                        lambda work: work(),
                        describe,
                        workers=VISION_CONCURRENCY,
                        cancel_check=job.raise_if_cancelled,
                    ):
                        all_states[split].append(row)
                        _write_line(handle, row)
                        done += 1
                        if done % 5 == 0 or done == total:
                            job.progress(done, total, f"vision {split}: {done}/{total}")
                            save(progress={"phase": f"vision:{split}", "done": done, "total": total})
        source_hashes = {
            split: _sha(
                json.dumps(
                    [
                        {
                            "image_ref": row.get("image_ref"),
                            "image_sha256": row.get("image_sha256"),
                            "reference": row.get("reference"),
                        }
                        for row in all_states[split]
                    ],
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode()
            )
            for split in SPLITS
        }
        manifest = {
            "manifest_version": 1,
            "id": experiment_id,
            "source": config["source"],
            "source_hashes": source_hashes,
            "vision_model_id": vision_card["id"],
            "vision_model_revision": vision_card.get("revision"),
            "vision_prompt_sha": _sha(stage_prompt.encode()),
            "schema_sha": _sha(json.dumps(schema, sort_keys=True).encode()) if schema else None,
            "generation": {
                "temperature": 0,
                "max_tokens": VISION_MAX_TOKENS,
                "seed": config.get("seed", 1),
                "response_format": _response_format(schema)["type"],
                "max_image_pixels": MAX_IMAGE_PIXELS,
                "concurrency": VISION_CONCURRENCY,
            },
            "created_at": _now(),
            "rows": {split: len(all_states[split]) for split in SPLITS},
            "row_status": {
                split: dict(Counter(row["status"] for row in all_states[split])) for split in SPLITS
            },
            "labels": {
                split: dict(
                    Counter(str(row["reference"]) for row in all_states[split] if _has_reference(row))
                )
                for split in SPLITS
            },
            "states": {split: _sha((directory / f"{split}.jsonl").read_bytes()) for split in SPLITS},
        }
        write_json(directory / "manifest.json", manifest)
        tasks = list(dict.fromkeys(config["tasks"]))
        models = list(dict.fromkeys(config["models"]))
        active_split = config.get("eval_split", "gold")
        save(
            progress={"phase": "vision_complete", "done": total, "total": total},
            manifest=manifest,
            warnings=_state_warnings(all_states, tasks, active_split),
        )
        job.raise_if_cancelled()

        downstream_prompt = str(config.get("downstream_prompt") or DEFAULT_DOWNSTREAM_PROMPT)
        labels = _label_names(all_states["train"])
        judge_model = config.get("judge_model") or None
        cells = len(models) * len(tasks)
        downstream_results: list[dict[str, Any]] = []

        def add(result: dict[str, Any], phase: str) -> None:
            downstream_results.append(result)
            save(
                runs=downstream_results,
                progress={"phase": phase, "done": len(downstream_results), "total": cells},
            )

        def serve(model_id: str) -> None:
            if model_server_status().get("model_id") != model_id:
                swap_model(model_id, job)

        for task in tasks:
            job.raise_if_cancelled()
            phase = f"downstream:{task}"
            dataset_id, labeled = _make_child_dataset(
                experiment_id=experiment_id,
                task=task,
                rows=all_states,
                downstream_prompt=downstream_prompt,
                root=lab,
                license_name=str(config.get("source", {}).get("license") or "local"),
                eval_split=active_split,
            )
            record["dataset_ids"].append(dataset_id)
            save(
                runs=downstream_results,
                progress={"phase": phase, "done": len(downstream_results), "total": cells},
            )
            for model_id in models:
                job.raise_if_cancelled()
                cell = {"model_id": model_id, "task": task, "dataset_id": dataset_id}
                model = model_by_id(model_id, lab_root=lab)
                runner = resolve_runner(model, None)
                if task not in (model.get("tasks") or []):
                    add(
                        {**cell, "status": "unsupported", "error": f"model does not declare task {task}"},
                        phase,
                    )
                    continue
                scorer = (
                    require_library(config["library_id"], task)
                    if config.get("library_id")
                    else library_for_task(task)
                )
                if scorer.get("id") == "judge":
                    if runner == "decision" and not judge_model:
                        add(
                            {
                                **cell,
                                "status": "failed",
                                "error": "reference-based judge scoring with a decision model requires a separate installed judge_model",
                            },
                            phase,
                        )
                        continue
                    if runner == "endpoint" and judge_model and judge_model != model_id:
                        add(
                            {
                                **cell,
                                "status": "failed",
                                "error": "an endpoint model can score itself as judge; a separate judge model cannot share the single active server",
                            },
                            phase,
                        )
                        continue
                predict_rest = partial(
                    _predict_unlabeled,
                    rows=all_states[active_split],
                    task=task,
                    model_id=model_id,
                    model=model,
                    dataset_id=dataset_id,
                    downstream_prompt=downstream_prompt,
                    labels=labels,
                    root=lab,
                    base_url=base_url,
                    token=token,
                    cancel_check=job.raise_if_cancelled,
                )
                if not labeled:
                    predictions = []
                    if runner == "endpoint":
                        serve(model_id)
                        predictions = predict_rest()
                    add(
                        {
                            **cell,
                            "status": "prediction_only",
                            "predictions": predictions,
                            "error": None
                            if predictions
                            else "no labeled evaluation rows; only endpoint models can emit prediction-only results",
                        },
                        phase,
                    )
                    continue
                if runner == "endpoint":
                    job.progress(len(downstream_results), cells, f"serving downstream model {model_id}")
                    serve(model_id)
                elif runner == "decision":
                    if model_server_status().get("model_id"):
                        from dgx_lab.model_server import stop_serving

                        stop_serving(job)
                    if scorer.get("id") == "judge":
                        swap_model(str(judge_model), job)
                try:
                    run = run_pipeline(
                        model_id=model_id,
                        dataset_id=dataset_id,
                        split=active_split,
                        library_id=config.get("library_id"),
                        judge_model=judge_model,
                        token=token,
                        root=lab,
                        on_progress=lambda d, t, message: job.progress(d, t, message),
                    )
                    predictions = predict_rest() if runner == "endpoint" else []
                    add(
                        {
                            **cell,
                            "status": _downstream_status(run),
                            "run_id": run.get("run_id"),
                            "result": run,
                            "prediction_only": predictions,
                        },
                        phase,
                    )
                except JobCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - each downstream cell is isolated
                    add({**cell, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}, phase)
        save(
            status="succeeded",
            finished_at=_now(),
            runs=downstream_results,
            progress={"phase": "complete", "done": len(downstream_results), "total": cells},
        )
        return record
    except JobCancelled:
        save(status="cancelled", finished_at=_now())
        raise
    except Exception as exc:
        save(status="failed", finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
        raise


def start_compound(config: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """Validate high-level choices and submit a serialized GPU pipeline job."""
    lab = ensure_data_layout(root or data_root())
    from dgx_lab.training.store import active_run as active_training_run

    running_training = active_training_run(lab)
    if running_training:
        raise ValueError(
            f"training run {running_training['id']} is using the GPU; wait for it to finish before starting a vision experiment"
        )
    if not config.get("name"):
        config["name"] = "vision experiment"
    if not isinstance(config.get("source"), dict):
        raise ValueError("source must describe a Hugging Face dataset or local image folder")
    if config["source"].get("kind") not in {"huggingface", "local"}:
        raise ValueError("source.kind must be 'huggingface' or 'local'")
    if config["source"]["kind"] == "local":
        local_path = Path(str(config["source"].get("path") or "")).expanduser().resolve()
        assert_under(local_path, lab)
        if not local_path.is_dir():
            raise ValueError("local image source must be an existing directory")
    vision_model = model_by_id(str(config.get("vision_model_id") or ""), lab_root=lab)
    if vision_model.get("modality") != "vision":
        raise ValueError("vision_model_id must identify a vision model")
    if not smoke_passed(str(vision_model["id"]), vision_model.get("revision"), lab):
        raise ValueError(
            "run the multimodal smoke test with the current model revision and vLLM image before starting a compound experiment"
        )
    if config.get("downstream_prompt") and "{state}" not in config["downstream_prompt"]:
        raise ValueError("the downstream prompt must contain {state}, where the image state is inserted")
    if config.get("state_schema") is not None and not isinstance(config["state_schema"], dict):
        raise ValueError("state_schema must be a JSON Schema object")
    tasks = config.get("tasks") or []
    models = config.get("models") or []
    if not tasks or any(task not in TASKS for task in tasks):
        raise ValueError("choose at least one supported downstream task")
    if not models:
        raise ValueError("choose at least one downstream model")
    for model_id in models:
        model = model_by_id(str(model_id), lab_root=lab)
        if not model.get("installed"):
            raise ValueError(f"downstream model {model_id} is not installed")
    eval_split = config.get("eval_split", "gold")
    if eval_split not in {"test", "gold"}:
        raise ValueError("eval_split must be test or gold")
    limit = config.get("limit")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100000
    ):
        raise ValueError("limit must be from 1 to 100000")
    config["tasks"], config["models"] = list(dict.fromkeys(tasks)), list(dict.fromkeys(models))
    for task in config["tasks"]:
        scorer = (
            require_library(config["library_id"], task)
            if config.get("library_id")
            else library_for_task(task)
        )
        if scorer.get("id") == "judge" and config.get("judge_model"):
            judge = model_by_id(str(config["judge_model"]), lab_root=lab)
            if not judge.get("installed") or not judge.get("attachable"):
                raise ValueError("judge_model must be an installed endpoint model")
    return submit(
        "compound-experiment", "pipeline", lambda job: run_compound(job, config, lab), params=config, root=lab
    )


def _reconcile(data: dict[str, Any], path: Path, root: Path | None) -> dict[str, Any]:
    """A record left ``running`` by a job that ended (crash, restart) takes the job's final status."""
    if data.get("status") != "running":
        return data
    try:
        job = get_job(str(data.get("id") or path.parent.name), root)
    except (FileNotFoundError, ValueError):
        return data
    if job.get("status") in _FINISHED:
        data.update(
            status=job["status"],
            finished_at=data.get("finished_at") or job.get("finished_at"),
            error=data.get("error") or job.get("error"),
        )
        write_json(path, data)
    return data


def get_compound(experiment_id: str, root: Path | None = None) -> dict[str, Any]:
    path = _record_path(experiment_id, root) / "experiment.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown vision experiment: {experiment_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return _reconcile(data, path, root) if isinstance(data, dict) else {}


def list_compounds(root: Path | None = None) -> list[dict[str, Any]]:
    """Summaries only: the list is polled, and full runs carry every prediction."""
    directory = ensure_data_layout(root or data_root()) / "vision-experiments"
    out = []
    for path in sorted(directory.glob("*/experiment.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        data = _reconcile(data, path, root)
        summary = {
            key: data.get(key)
            for key in (
                "id",
                "name",
                "status",
                "created_at",
                "finished_at",
                "progress",
                "dataset_ids",
                "error",
            )
        }
        summary["warnings"] = data.get("warnings") or []
        summary["row_status"] = (data.get("manifest") or {}).get("row_status")
        summary["runs"] = [{key: run.get(key) for key in _RUN_SUMMARY} for run in data.get("runs") or []]
        out.append(summary)
    return out
