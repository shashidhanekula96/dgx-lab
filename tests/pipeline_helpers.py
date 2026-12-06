"""Small lab fixtures shared by the pipeline, prompt and sweep tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest

from dgx_lab.energy import PowerSampler

LABELS = ["billing", "tech"]
REPO = Path(__file__).resolve().parents[1]


def _row(dataset_id: str, task: str, split: str, index: int, fields: bool) -> dict[str, Any]:
    label = LABELS[index % 2]
    if task == "extract":
        context, question, answer = (
            f"Order {index} ships on day {index + 2}.",
            "When does it ship?",
            f"day {index + 2}",
        )
        prompt = (
            f"Answer with the shortest span from the context.\n\nContext: {context}\n\nQuestion: {question}"
        )
        mapped = {"context": context, "question": question, "answer": answer}
        reference = answer
    else:
        text = f"ticket {split} {index} about {label}"
        prompt = f"Reply with exactly one label from: {', '.join(LABELS)}.\n\n{text}"
        mapped = {"text": text, "label": label, "labels": ", ".join(LABELS)}
        reference = label
    row: dict[str, Any] = {
        "id": f"{dataset_id}-{split}-{index}",
        "task": task,
        "split": split,
        "source": "test",
        "license": "cc0-1.0",
        "reference": reference,
        "messages": [{"role": "user", "content": prompt}],
    }
    if fields:
        row["fields"] = mapped
    return row


def make_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_id: str = "tickets",
    task: str = "categorize",
    *,
    fields: bool = True,
    rows: int = 3,
) -> Path:
    """Write a catalog card and train/test/gold splits under ``tmp_path/lab``. Returns the lab root."""
    lab = tmp_path / "lab"
    monkeypatch.setenv("DGX_LAB_ROOT", str(lab))
    config = tmp_path / "dataset-configs"
    config.mkdir(parents=True, exist_ok=True)
    (config / f"{dataset_id}.yaml").write_text(
        f"id: {dataset_id}\nname: {dataset_id}\ntask: {task}\nlocal_dir: {dataset_id}\nlicense: cc0-1.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("dgx_lab.catalog.datasets_config_dir", lambda root=None: config)
    folder = lab / "datasets" / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test", "gold"):
        lines = [json.dumps(_row(dataset_id, task, split, i, fields)) for i in range(rows)]
        (folder / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lab


def fake_power(monkeypatch: pytest.MonkeyPatch, watts: float = 100.0, mem_mib: float = 2048.0) -> None:
    """Replace nvidia-smi with a constant reading and a clock that advances 1 s per sample."""
    ticks = iter(range(10_000))
    monkeypatch.setattr(
        "dgx_lab.pipeline.PowerSampler",
        lambda: PowerSampler(
            interval_s=60.0, query=lambda: (watts, mem_mib), clock=lambda: float(next(ticks))
        ),
    )


def echo_predictor(tokens: int = 10) -> tuple[list[dict[str, Any]], Any]:
    """Endpoint stand-in that answers with the reference and records the messages it was sent."""
    seen: list[dict[str, Any]] = []

    def predictor(runner: str, row: dict[str, Any], **kwargs: Any) -> tuple[str, float, int, int]:
        seen.append({"runner": runner, "messages": row.get("messages"), **kwargs})
        return str(row.get("reference") or ""), 5.0, tokens, 20

    return seen, predictor


def model_cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A writable copy of the repo's model cards. Returns the models config directory."""
    configs = tmp_path / "repo"
    shutil.copytree(REPO / "configs" / "models", configs / "configs" / "models", dirs_exist_ok=True)
    monkeypatch.setattr("dgx_lab.catalog.repo_root", lambda: configs)
    return configs / "configs" / "models"


def chat_server(
    content: str = "billing", completion_tokens: int = 3, prompt_tokens: int = 12
) -> tuple[list[dict[str, Any]], httpx.MockTransport]:
    """Stand-in for the loopback vLLM server. Records each JSON body it was sent."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.read()))
        usage = {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens}
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": usage})

    return sent, httpx.MockTransport(handler)


def mock_endpoint(monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport) -> None:
    """Send the pipeline's scoring requests to ``transport`` and treat every model as served."""
    monkeypatch.setattr(
        "dgx_lab.pipeline._endpoint_client", lambda concurrency: httpx.Client(transport=transport)
    )
    monkeypatch.setattr("dgx_lab.pipeline._assert_served", lambda *args, **kwargs: None)
    monkeypatch.setenv("DGX_LAB_API_TOKEN", "test-token")
