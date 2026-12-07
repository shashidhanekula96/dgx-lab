"""LoRA (or, up to 1B parameters, full) fine-tune of a chat model on the reference answers of a dataset.

Plain torch + transformers + peft. The prompt is rendered with the model's own chat template (thinking off when the
template has the switch, so the tuned model answers directly) and only the answer tokens carry loss. The adapter is
saved, and by default merged into a copy of the base weights so vLLM serves the result like any other model.
"""

from __future__ import annotations

import gc
import random
import shutil
from pathlib import Path
from typing import Any

from dgx_lab.training.config import derived
from dgx_lab.training.context import TrainContext
from dgx_lab.training.data import load_training_rows
from dgx_lab.training.trainers.common import (
    make_optimizer,
    make_scheduler,
    refuse_existing,
    run_loop,
    run_lr_find,
    source_dir,
)

LABEL_TASKS = {"categorize", "route"}  # tasks with a cheap exact-match val_score
SCORE_ROWS = 64
BUCKET = 32  # micro-batches per length-sorted bucket: less padding, order still shuffled
BASE_EXTRAS = ("generation_config.json", "chat_template.jinja", "chat_template.json", "LICENSE")
TARGET_PRESETS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


def template_kwargs(tok: Any) -> dict[str, Any]:
    return (
        {"enable_thinking": False}
        if "enable_thinking" in str(getattr(tok, "chat_template", "") or "")
        else {}
    )


def encode(rows: list[dict[str, Any]], tok: Any, max_len: int) -> tuple[list[dict[str, Any]], int]:
    """``(items, truncated)``. An item holds prompt ids, answer ids ending in EOS, and the reference text.

    Too-long rows lose the start of the prompt first; the answer is cut only when it alone fills half of ``max_len``.
    """
    kwargs = template_kwargs(tok)
    items: list[dict[str, Any]] = []
    truncated = 0
    for row in rows:
        reference = str(row.get("reference") or "")
        if not reference.strip():
            continue
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True, **kwargs)
        prompt = tok(text, add_special_tokens=False)["input_ids"]
        answer = tok(reference, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(prompt) + len(answer) > max_len:
            truncated += 1
            prompt = prompt[-max(max_len - len(answer), max_len // 2) :]
            answer = answer[: max_len - len(prompt)]
        items.append({"prompt": prompt, "answer": answer, "reference": reference})
    return items, truncated


def batches(items: list[dict[str, Any]], micro: int, rng: random.Random) -> list[list[dict[str, Any]]]:
    """Shuffled micro-batches of similar length."""
    order = list(items)
    rng.shuffle(order)
    out: list[list[dict[str, Any]]] = []
    for start in range(0, len(order), micro * BUCKET):
        bucket = sorted(
            order[start : start + micro * BUCKET], key=lambda item: len(item["prompt"]) + len(item["answer"])
        )
        out.extend(bucket[i : i + micro] for i in range(0, len(bucket), micro))
    rng.shuffle(out)
    return out


def collate(items: list[dict[str, Any]], pad_id: int, device: Any) -> dict[str, Any]:
    import torch

    width = max(len(item["prompt"]) + len(item["answer"]) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    for index, item in enumerate(items):
        seq = item["prompt"] + item["answer"]
        ids[index, : len(seq)] = torch.tensor(seq)
        labels[index, len(item["prompt"]) : len(seq)] = torch.tensor(item["answer"])
        attention[index, : len(seq)] = 1
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device), "labels": labels.to(device)}


def greedy(
    model: Any, tok: Any, items: list[dict[str, Any]], device: Any, *, max_new: int, batch_size: int = 16
) -> list[str]:
    """Greedy answers, left-padded batches."""
    import torch

    out: list[str] = []
    pad = tok.pad_token_id
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        width = max(len(item["prompt"]) for item in chunk)
        ids = torch.tensor(
            [[pad] * (width - len(item["prompt"])) + item["prompt"] for item in chunk], device=device
        )
        mask = torch.tensor(
            [[0] * (width - len(item["prompt"])) + [1] * len(item["prompt"]) for item in chunk], device=device
        )
        with torch.no_grad(), _autocast(device):
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad,
                eos_token_id=tok.eos_token_id,
            )
        out.extend(text.strip() for text in tok.batch_decode(gen[:, width:], skip_special_tokens=True))
    return out


def _autocast(device: Any) -> Any:
    import torch

    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_targets(model: Any, targets: str | list[str]) -> str | list[str]:
    """peft ``target_modules`` for ``lora.targets``: ``all-linear`` as is, a preset or a list of layer names narrowed to
    the ones this model has. Raises ``ValueError`` when none of them is one of its linear layers."""
    import torch

    if targets == "all-linear":
        return targets
    names = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    wanted = TARGET_PRESETS[targets] if isinstance(targets, str) else targets
    found = [item for item in wanted if any(name == item or name.endswith("." + item) for name in names)]
    if not found:
        layers = sorted({name.rsplit(".", 1)[-1] for name in names})
        label = targets if isinstance(targets, str) else ", ".join(targets)
        raise ValueError(
            f"LoRA targets ({label}) match no linear layer of this model; its layers are {', '.join(layers)}"
        )
    return found


def copy_base_extras(base_dir: Path, dest: Path) -> None:
    for name in BASE_EXTRAS:
        if (base_dir / name).exists() and not (dest / name).exists():
            shutil.copy2(base_dir / name, dest / name)


def train(ctx: TrainContext) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dgx_lab.catalog import dataset_by_id
    from dgx_lab.scoring import score_pair

    run = ctx.config
    hyper, seed, lora = run["hyper"], int(run["data"]["seed"]), run.get("lora")
    merge = lora is None or bool(lora["merge"])  # a full fine-tune always writes a model
    lr_find = run.get("mode") == "lr_find"
    if not lr_find:  # a range test writes nothing
        refuse_existing(ctx.model_dir if merge else None, ctx.adapter_dir if lora else None)
    base_dir = source_dir(ctx)
    task = dataset_by_id(run["dataset_id"], lab_root=ctx.root, materialize=False)["task"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # bf16 base under LoRA (peft keeps the adapter in fp32); fp32 master weights for a full fine-tune or on CPU
    dtype = torch.bfloat16 if device.type == "cuda" and lora else torch.float32

    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_rows, val_rows = load_training_rows(run, ctx.root, report_to=ctx.dir)
    max_len = int(hyper["max_len"])
    train_items, cut = encode(train_rows, tok, max_len)
    val_items, val_cut = encode(val_rows, tok, max_len)
    if not train_items or not val_items:
        raise ValueError(
            f"{run['dataset_id']} gave {len(train_items)} training and {len(val_items)} validation rows"
        )
    notes: list[str] = []
    if cut or val_cut:
        notes.append(
            f"{cut} training and {val_cut} validation rows were longer than {max_len} tokens and were truncated."
        )

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype, device_map={"": device})
    if hyper["grad_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if lora:
        from peft import LoraConfig, get_peft_model

        targets = resolve_targets(model, lora["targets"])
        if isinstance(targets, list):
            notes.append(
                f"LoRA on {', '.join(targets)}"
                + (" (rank-stabilised scaling)." if lora.get("rslora") else ".")
            )
        model = get_peft_model(
            model,
            LoraConfig(
                r=int(lora["rank"]),
                lora_alpha=int(lora["alpha"]),
                lora_dropout=float(lora["dropout"]),
                target_modules=targets,
                use_rslora=bool(lora.get("rslora", False)),
                task_type="CAUSAL_LM",
            ),
        )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    every = sum(p.numel() for p in model.parameters())
    notes.append(f"Trained {trainable:,} of {every:,} parameters ({100 * trainable / every:.2f}%).")
    model.train()
    optimizer = make_optimizer(
        [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(hyper["lr"])}], hyper
    )
    total = int(run["lr_find"]["lr_find_steps"]) if lr_find else derived(run, len(train_items))["total_steps"]
    scheduler = make_scheduler(optimizer, total, hyper, lr_find=run.get("lr_find"))
    pad = tok.pad_token_id
    micro = int(hyper["micro_batch"])
    score_items = val_items[:SCORE_ROWS] if task in LABEL_TASKS else []
    max_new = min(32, max((len(item["answer"]) for item in score_items), default=1) + 2)

    def micro_step(
        chunk: list[dict[str, Any]], _epoch: int, window: list[list[dict[str, Any]]]
    ) -> dict[str, Any]:
        window_tokens = sum(len(item["answer"]) for part in window for item in part)
        batch = collate(chunk, pad, device)
        with _autocast(device):
            loss = model(
                **batch, num_items_in_batch=window_tokens
            ).loss  # summed over the window, so accumulation is exact
        loss.backward()
        own = sum(len(item["answer"]) for item in chunk)
        return {
            "loss": float(loss.item()) * window_tokens / own,
            "rows": len(chunk),
            "tokens": int(batch["attention_mask"].sum()),
        }

    def evaluate() -> tuple[float, float | None]:
        model.eval()
        total, count = 0.0, 0
        ordered = sorted(val_items, key=lambda item: len(item["prompt"]) + len(item["answer"]))
        with torch.no_grad(), _autocast(device):
            for start in range(0, len(ordered), micro * 2):
                chunk = ordered[start : start + micro * 2]
                total += float(model(**collate(chunk, pad, device), num_items_in_batch=1).loss)
                count += sum(len(item["answer"]) for item in chunk)
        score = None
        if score_items:
            answers = greedy(model, tok, score_items, device, max_new=max_new)
            score = sum(
                score_pair(task, a, item["reference"])["exact"]
                for a, item in zip(answers, score_items, strict=False)
            ) / len(score_items)
        model.train()
        return total / count, score

    def epoch_batches(epoch: int) -> list[list[dict[str, Any]]]:
        return batches(train_items, micro, random.Random(seed + epoch))

    if lr_find:
        out = run_lr_find(
            ctx,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch_batches=epoch_batches,
            micro_step=micro_step,
        )
        return {
            "stopped": out["stopped"],
            "model_dir": None,
            "adapter_dir": None,
            "metric": "loss",
            "notes": out["notes"] + notes,
            "lr_find": out["lr_find"],
        }

    metric = "accuracy" if score_items else "loss"
    out = run_loop(
        ctx,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch_batches=epoch_batches,
        micro_step=micro_step,
        evaluate=evaluate,
        metric=metric,
    )
    if out["stopped"]:
        return {"stopped": True, "model_dir": None, "adapter_dir": None, "metric": metric, "notes": []}
    notes.extend(out["notes"])
    watched = "validation score" if out["stop_metric"] == "val_score" else "validation loss"
    if out["early_stopped"]:
        notes.append(f"Stopped early at step {out['step']}: the {watched} stopped improving.")
    if hyper["save"] == "best" and out["best_step"] is not None:
        notes.append(f"Kept the weights from step {out['best_step']}, the best {watched}.")
    if device.type == "cuda":
        notes.append(f"Peak GPU memory while training: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB.")

    model.eval()
    probe = val_items[:1]
    expected = greedy(model, tok, probe, device, max_new=32)[0]
    adapter_dir = None
    if lora:
        ctx.phase("merging" if merge else "saving")
        model.save_pretrained(ctx.adapter_dir)
        tok.save_pretrained(ctx.adapter_dir)
        adapter_dir = ctx.adapter_dir
        if not merge:
            return {
                "stopped": False,
                "model_dir": None,
                "adapter_dir": adapter_dir,
                "metric": metric,
                "notes": notes,
            }
        del model, optimizer
        _free()
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype, device_map={"": device})
        model = PeftModel.from_pretrained(base, ctx.adapter_dir).merge_and_unload()
    else:
        model = model.to(torch.bfloat16)
    ctx.phase("saving")
    model.config.use_cache = True
    model.save_pretrained(ctx.model_dir)
    tok.save_pretrained(ctx.model_dir)
    copy_base_extras(base_dir, ctx.model_dir)
    del model
    _free()
    reloaded = AutoModelForCausalLM.from_pretrained(ctx.model_dir, dtype=dtype, device_map={"": device})
    got = greedy(reloaded, tok, probe, device, max_new=32)[0]
    del reloaded
    _free()
    if got != expected:
        notes.append(
            f"Check: the saved model answered {got!r} where the trained one answered {expected!r} on a "
            "validation row (bf16 rounding when merging)."
        )
    return {
        "stopped": False,
        "model_dir": ctx.model_dir,
        "adapter_dir": adapter_dir,
        "metric": metric,
        "notes": notes,
    }
