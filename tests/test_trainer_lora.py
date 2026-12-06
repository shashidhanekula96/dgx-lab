# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""LoRA trainer through the real worker on a tiny random Qwen2 built on the fly: CPU, no downloads."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pipeline_helpers import make_dataset, model_cards

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from dgx_lab.training import store, worker  # noqa: E402
from dgx_lab.training.config import validate_config  # noqa: E402
from dgx_lab.training.context import TrainContext  # noqa: E402
from dgx_lab.training.data import row_prompt  # noqa: E402
from dgx_lab.training.trainers import lora  # noqa: E402
from dgx_lab.training.trainers.common import suggest_lr

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
CARD = {"engine": "vllm", "params_b": 0.001}


def tiny_model(dest: Path, corpus: list[str]) -> None:
    """A byte-level BPE (what Qwen2's tokenizer loads) trained on ``corpus`` and a random 2-layer Qwen2."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    special = ["<pad>", "<|im_start|>", "<|im_end|>"]
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<|im_end|>", additional_special_tokens=special[1:]
    )
    tok.chat_template = TEMPLATE
    tok.save_pretrained(dest)
    config = transformers.Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(dest)


@pytest.fixture()
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = make_dataset(tmp_path, monkeypatch, "tickets", "categorize", rows=96)
    configs = model_cards(tmp_path, monkeypatch)
    (configs / "tiny-chat.yaml").write_text(
        "id: tiny-chat\nname: Tiny chat\nrepo: test/tiny-chat\nfamily: qwen\nmodality: text\nrole: serve\n"
        "local_dir: tiny-chat\ndtype: float32\nparams_b: 0.001\nengine: vllm\nserved_name: tiny-chat\n"
        "license: apache-2.0\ntasks: [categorize]\n",
        encoding="utf-8",
    )
    tiny_model(
        root / "models" / "tiny-chat",
        (root / "datasets" / "tickets" / "train.jsonl").read_text().splitlines(),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # same path on every machine
    yield root


def _run(
    lab: Path,
    *,
    name: str = "tiny-tuned",
    base: str = "tiny-chat",
    lora_: dict[str, Any] | None = None,
    top: dict[str, Any] | None = None,
    **hyper: Any,
) -> str:
    raw = {
        "name": name,
        "base_model": base,
        "dataset_id": "tickets",
        "data": {"val_fraction": 0.2},
        "hyper": {
            "epochs": 2,
            "micro_batch": 4,
            "grad_accum": 2,
            "lr": 5e-3,
            "max_len": 64,
            "warmup_ratio": 0.1,
            "grad_checkpointing": False,
            "early_stop_patience": 0,
            **hyper,
        },
        "lora": {"rank": 4, "alpha": 8, "dropout": 0.0, **(lora_ or {})},
        **(top or {}),
    }
    return store.create(validate_config(raw, CARD), {}, lab)


def _trained_params(run_id: str, lab: Path) -> int:
    note = next(n for n in store.read_result(run_id, lab)["notes"] if n.startswith("Trained "))
    return int(note.split()[1].replace(",", ""))


def test_lora_run_writes_adapter_and_a_loadable_merged_model(
    lab: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[dict[str, Any]]] = []
    encode = lora.encode
    monkeypatch.setattr(lora, "encode", lambda rows, *a: seen.append(rows) or encode(rows, *a))
    run_id = _run(lab)
    assert worker.run(store.run_path(run_id, lab)) == 0
    status = store.read_status(run_id, lab)
    assert status["state"] == "succeeded" and status["step"] == status["total_steps"] == 20, status
    trained, val = seen
    assert {row_prompt(r) for r in trained}.isdisjoint({row_prompt(r) for r in val})

    metrics = store.read_metrics(run_id, lab)
    assert [line["step"] for line in metrics["steps"]] == list(range(1, 21))
    assert {"loss", "lr", "grad_norm", "tokens_per_s"} <= set(metrics["steps"][0])
    assert metrics["steps"][0]["lr"] == 0.0 and metrics["steps"][2]["lr"] > 0  # two warmup steps
    assert len(metrics["evals"]) == 2 and metrics["evals"][0]["metric"] == "accuracy"
    assert metrics["evals"][-1]["val_loss"] < metrics["evals"][0]["val_loss"]
    assert 0.0 <= metrics["evals"][-1]["val_score"] <= 1.0
    assert metrics["steps"][-1]["loss"] < metrics["steps"][0]["loss"]

    result = store.read_result(run_id, lab)
    assert result["model_id"] == "tiny-tuned" and result["adapter_dir"].endswith("adapters/tiny-tuned")
    assert any("parameters" in note for note in result["notes"])
    assert not any(note.startswith("Check:") for note in result["notes"]), result["notes"]
    assert (lab / "adapters" / "tiny-tuned" / "adapter_model.safetensors").exists()
    merged = transformers.AutoModelForCausalLM.from_pretrained(lab / "models" / "tiny-tuned")
    assert merged.config.model_type == "qwen2"
    assert (lab / "models" / "tiny-tuned" / "tokenizer_config.json").exists()


def test_stop_then_resume_continues_from_the_saved_step(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_step = TrainContext.log_step

    def stop_after_three(self: TrainContext, step: int, *a: Any, **k: Any) -> None:
        log_step(self, step, *a, **k)
        if step == 3 and not self.resume:
            self.request_stop()

    monkeypatch.setattr(TrainContext, "log_step", stop_after_three)
    run_id = _run(lab, epochs=1, save="last")
    path = store.run_path(run_id, lab)
    assert worker.run(path) == 0
    status = store.read_status(run_id, lab)
    assert status["state"] == "cancelled" and status["step"] == 3
    assert (path / "checkpoints" / "last" / "state.pt").exists()
    assert not (lab / "models" / "tiny-tuned").exists()

    assert worker.run(path, resume=True) == 0
    status = store.read_status(run_id, lab)
    assert status["state"] == "succeeded" and status["step"] == 10
    steps = [line["step"] for line in store.read_metrics(run_id, lab)["steps"]]
    assert steps == list(range(1, 11))
    assert not (path / "checkpoints" / "last").exists()  # a finished run drops its resume state


def test_existing_output_is_never_overwritten(lab: Path) -> None:
    (lab / "adapters" / "tiny-tuned").mkdir(parents=True)
    run_id = _run(lab)
    assert worker.run(store.run_path(run_id, lab)) == 1
    assert "already exists" in store.read_status(run_id, lab)["error"]


def test_encode_masks_the_prompt_and_truncates_from_the_left(lab: Path) -> None:
    tok = transformers.AutoTokenizer.from_pretrained(lab / "models" / "tiny-chat")
    row = {
        "messages": [{"role": "user", "content": "ticket train 1 about billing " * 20}],
        "reference": "billing",
    }
    (item,), cut = lora.encode([row], tok, 64)
    assert cut == 1 and len(item["prompt"]) + len(item["answer"]) == 64
    assert item["answer"][-1] == tok.eos_token_id and tok.decode(item["answer"][:-1]) == "billing"
    batch = lora.collate([item], tok.pad_token_id, "cpu")
    assert (batch["labels"][0] != -100).sum() == len(item["answer"])


def test_target_presets_and_rslora(lab: Path) -> None:
    counts = {}
    for preset in ("attention", "mlp"):
        run_id = _run(
            lab,
            name=f"tiny-{preset}",
            epochs=1,
            lora_={"targets": preset, "rslora": preset == "mlp", "merge": False},
        )
        assert worker.run(store.run_path(run_id, lab)) == 0, store.read_status(run_id, lab)["error"]
        counts[preset] = _trained_params(run_id, lab)
        adapter = json.loads((lab / "adapters" / f"tiny-{preset}" / "adapter_config.json").read_text())
        assert set(adapter["target_modules"]) == set(lora.TARGET_PRESETS[preset])
        assert adapter["use_rslora"] is (preset == "mlp")
    # rank 4, two layers: q,k,v,o = 4*(32+32) + 4*(32+16)*2 + 4*(32+32) per layer; gate,up,down = 3*4*(32+64)
    assert counts == {"attention": 2 * (2 * 4 * 64 + 2 * 4 * 48), "mlp": 2 * 3 * 4 * 96}


def test_an_explicit_target_list_is_checked_against_the_model(lab: Path) -> None:
    model = transformers.AutoModelForCausalLM.from_pretrained(lab / "models" / "tiny-chat")
    assert lora.resolve_targets(model, ["q_proj", "nope"]) == ["q_proj"]
    assert lora.resolve_targets(model, "all-linear") == "all-linear"
    run_id = _run(lab, lora_={"targets": ["c_attn", "c_proj"]})
    assert worker.run(store.run_path(run_id, lab)) == 1
    error = store.read_status(run_id, lab)["error"]
    assert "match no linear layer" in error and "q_proj" in error


def test_adafactor_trains(lab: Path) -> None:
    run_id = _run(lab, optimizer="adafactor", lora_={"merge": False})
    assert worker.run(store.run_path(run_id, lab)) == 0, store.read_status(run_id, lab)["error"]
    evals = store.read_metrics(run_id, lab)["evals"]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"]


def test_stop_metric_val_score_and_min_delta_end_the_run(lab: Path) -> None:
    run_id = _run(
        lab,
        eval_every=1,
        early_stop_patience=1,
        stop_metric="val_score",
        min_delta=1.0,
        lora_={"merge": False},
    )
    assert worker.run(store.run_path(run_id, lab)) == 0
    evals = store.read_metrics(run_id, lab)["evals"]
    assert [e["step"] for e in evals] == [1, 2]  # no score can rise by a whole 1.0 after the first evaluation
    assert store.read_status(run_id, lab)["best"]["step"] == 1
    notes = store.read_result(run_id, lab)["notes"]
    assert any("validation score stopped improving" in n for n in notes), notes


def test_lr_find_writes_a_curve_and_nothing_else(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[Any] = []
    monkeypatch.setattr("dgx_lab.training.register.register", lambda *a: registered.append(a))
    (lab / "models" / "tiny-tuned").mkdir()  # a range test writes no model, so an existing name is no problem
    run_id = _run(
        lab,
        scheduler="lr_range",
        warmup_ratio=0.0,
        top={"mode": "lr_find", "lr_find": {"lr_find_steps": 25, "lr_find_min": 1e-5, "lr_find_max": 1e-1}},
    )
    path = store.run_path(run_id, lab)
    assert worker.run(path) == 0, store.read_status(run_id, lab)["error"]
    status, result = store.read_status(run_id, lab), store.read_result(run_id, lab)
    assert (
        status["state"] == "succeeded" and status["total_steps"] == 25 and status["result_model_id"] is None
    )
    curve = result["lr_find"]["curve"]
    assert 1 < len(curve) <= 25 and curve[0][0] == pytest.approx(1e-5)
    assert all(b[0] > a[0] for a, b in zip(curve, curve[1:], strict=False))
    assert result["lr_find"]["suggested_lr"] == suggest_lr(curve, 1e-5)
    assert result["metric"] == "loss" and result["model_dir"] is None and result["adapter_dir"] is None
    assert result["model_id"] is None and not registered and result["checkpoints"] == []
    assert not (lab / "adapters" / "tiny-tuned").exists() and not any(
        (lab / "models" / "tiny-tuned").iterdir()
    )
    assert not (path / "checkpoints").exists() and not store.read_metrics(run_id, lab)["evals"]


def test_keep_checkpoints_best_leaves_only_best(lab: Path) -> None:
    run_id = _run(lab, eval_every=3, save="best", top={"after": {"keep_checkpoints": "best"}})
    path = store.run_path(run_id, lab)
    assert worker.run(path) == 0
    assert [p.name for p in (path / "checkpoints").iterdir()] == ["best"]
    assert [c["name"] for c in store.read_result(run_id, lab)["checkpoints"]] == ["best"]
    assert (lab / "models" / "tiny-tuned" / "config.json").exists()


@pytest.mark.parametrize("optimizer", ["adamw", "adafactor"])
def test_stop_and_resume_is_bit_identical(lab: Path, monkeypatch: pytest.MonkeyPatch, optimizer: str) -> None:
    from safetensors.torch import load_file

    stopping = _run(
        lab, name="tiny-b", optimizer=optimizer, eval_every=4, save="last", lora_={"merge": False}
    )
    log_step = TrainContext.log_step

    def stop_after_three(self: TrainContext, step: int, *a: Any, **k: Any) -> None:
        log_step(self, step, *a, **k)
        if step == 3 and self.run_id == stopping and not self.resume:
            self.request_stop()

    monkeypatch.setattr(TrainContext, "log_step", stop_after_three)
    whole = _run(lab, name="tiny-a", optimizer=optimizer, eval_every=4, save="last", lora_={"merge": False})
    assert worker.run(store.run_path(whole, lab)) == 0
    assert worker.run(store.run_path(stopping, lab)) == 0
    assert store.read_status(stopping, lab)["state"] == "cancelled"
    assert worker.run(store.run_path(stopping, lab), resume=True) == 0
    a = load_file(lab / "adapters" / "tiny-a" / "adapter_model.safetensors")
    b = load_file(lab / "adapters" / "tiny-b" / "adapter_model.safetensors")
    assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)
    losses = [[line["loss"] for line in store.read_metrics(r, lab)["steps"]] for r in (whole, stopping)]
    assert losses[0] == losses[1]


def test_a_tuned_model_is_a_base_and_its_card_records_the_chain(lab: Path) -> None:
    from dgx_lab.catalog import model_by_id

    first = _run(lab, epochs=1)
    assert worker.run(store.run_path(first, lab)) == 0
    second = _run(lab, name="tiny-tuned-2", base="tiny-tuned", epochs=1)
    assert worker.run(store.run_path(second, lab)) == 0, store.read_status(second, lab)["error"]
    card = model_by_id("tiny-tuned-2", lab_root=lab)
    assert card["trained_from"]["base_model"] == "tiny-tuned" and card["trained_from"]["run_id"] == second
    assert model_by_id("tiny-tuned", lab_root=lab)["trained_from"]["base_model"] == "tiny-chat"
    assert (lab / "models" / "tiny-tuned-2" / "config.json").exists()
