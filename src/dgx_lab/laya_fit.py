# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Fine-tune Laya on a lab train split and write a checkpoint the decision runner can load.

The update is the published RLCD loop: noisy-logit policy gradient plus soft cross-entropy,
then a temperature fit on rows withheld from those updates. Gold is never a fit split.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dgx_lab.checks import prompt_key
from dgx_lab.corpus import load_split
from dgx_lab.paths import data_root, ensure_data_layout
from dgx_lab.pipeline import choice_options
from dgx_lab.scoring import case_prompt

CALIB_MAX = 400
FIT_SEED = 1


def one_hot(options: list[str], label: str) -> list[float] | None:
    key = label.strip()
    if key not in options:
        return None
    target = [0.0] * len(options)
    target[options.index(key)] = 1.0
    return target


def holdout_indexes(
    n: int, *, seed: int = FIT_SEED, calib_max: int = CALIB_MAX
) -> tuple[list[int], list[int]]:
    """Indexes for the temperature slice, then the rows that receive gradient updates."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    n_calib = min(calib_max, n // 10)
    calib = sorted(order[:n_calib])
    train = sorted(order[n_calib:])
    return calib, train


def unseen_calibration(calib: list[dict[str, Any]], train: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calibration rows whose prompt the model did not train on. A repeated prompt would make it look more certain
    than it is, which fits a temperature that is too low. Items without a key (custom builders) are kept."""
    seen = {item["key"] for item in train if "key" in item}
    return [item for item in calib if item.get("key") not in seen]


def choice_items(rows: list[dict[str, Any]], tok: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One choice sequence per row, in the same prompt and option order the scorer uses."""
    from laya.common import QTYPES, build_sequence, render_options

    items: list[dict[str, Any]] = []
    max_len = int(cfg["max_len"])
    head_max_len = int(cfg["head_max_len"])
    for row in rows:
        state = case_prompt(row)
        options = choice_options(state)
        target = one_hot(options, str(row.get("reference") or ""))
        if target is None or not options:
            continue
        question = {"t": "choice", "ins": state, "crit": {option: option for option in options}}
        seq, markers = build_sequence(tok, state, question, max_len, head_max_len)
        if len(markers) != len(render_options(question)):
            continue
        items.append(
            {
                "ids": seq,
                "markers": markers,
                "qtype": QTYPES["choice"],
                "target": target,
                "label": target.index(1.0),
                "answer": options[target.index(1.0)],  # the label text, for per-class weights
                "key": prompt_key(state),
            }
        )
    return items


def collate_train_batch(items: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch

    n = len(items)
    width = max(len(item["ids"]) for item in items)
    kmax = max(len(item["markers"]) for item in items)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    attention = torch.zeros((n, width), dtype=torch.long)
    marker_pos = torch.zeros((n, kmax), dtype=torch.long)
    marker_mask = torch.zeros((n, kmax), dtype=torch.bool)
    target = torch.zeros((n, kmax), dtype=torch.float32)
    for index, item in enumerate(items):
        ids[index, : len(item["ids"])] = torch.tensor(item["ids"])
        attention[index, : len(item["ids"])] = 1
        k = len(item["markers"])
        marker_pos[index, :k] = torch.tensor(item["markers"])
        marker_mask[index, :k] = True
        target[index, : len(item["target"])] = torch.tensor(item["target"], dtype=torch.float32)
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "marker_pos": marker_pos,
        "marker_mask": marker_mask,
        "target": target,
        "qtype": torch.tensor([item["qtype"] for item in items]),
        "label": torch.tensor([item["label"] for item in items]),
    }


def fitted_config(cfg: dict[str, Any], temperature: list[float], *, model_name: str) -> dict[str, Any]:
    """Per-type temperatures replace inherited option-count buckets."""
    out = dict(cfg)
    out.pop("temperature_by_options", None)
    out["fine_tuned"] = True
    out["model_name"] = model_name
    out["temperature"] = temperature
    return out


def _fit_one_temp(pairs: list[tuple[Any, list[float]]]) -> float:
    import torch

    if len(pairs) < 10:
        return 1.0
    kmax = max(len(logits) for logits, _ in pairs)
    stacked = torch.full((len(pairs), kmax), -1e4)
    target = torch.zeros((len(pairs), kmax))
    for index, (logits, gold) in enumerate(pairs):
        stacked[index, : len(logits)] = torch.tensor(logits)
        target[index, : len(gold)] = torch.tensor(gold, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure() -> Any:
        opt.zero_grad()
        loss = -(target * torch.log_softmax(stacked / log_t.exp(), -1)).sum(-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.clamp(log_t.exp(), 0.1, 10.0).item())


def _save_checkpoint(
    model: Any,
    tok: Any,
    cfg: dict[str, Any],
    dest: Path,
    *,
    temperature: list[float],
    model_name: str,
) -> None:
    from safetensors.torch import save_file

    dest.mkdir(parents=True, exist_ok=True)
    weights = {key: value.half().contiguous().cpu() for key, value in model.state_dict().items()}
    save_file(weights, dest / "model.safetensors")
    model.encoder.config.save_pretrained(dest / "encoder")
    tok.save_pretrained(dest / "tokenizer")
    written = fitted_config(cfg, temperature, model_name=model_name)
    (dest / "rl_agent_config.json").write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")


def noise_sigma(epoch: int, epochs: int, start: float = 0.4, end: float = 0.1) -> float:
    """Exploration noise for ``epoch`` (0-based): linear from ``start`` on the first epoch to ``end`` on the last."""
    return start + (end - start) * (epoch / max(1, epochs - 1))


def load_source(source_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Tokenizer and ``rl_agent_config.json`` of a Laya checkpoint."""
    from laya.agent import _fix_tokenizer_config
    from transformers import AutoTokenizer

    _fix_tokenizer_config(str(source_dir))
    tok = AutoTokenizer.from_pretrained(source_dir / "tokenizer")
    with (source_dir / "rl_agent_config.json").open(encoding="utf-8") as handle:
        return tok, json.load(handle)


def load_model(cfg: dict[str, Any], source_dir: Path, device: Any, *, checkpointing: bool = True) -> Any:
    """The checkpoint's weights on ``device``, in train mode."""
    from laya.common import build_model
    from safetensors.torch import load_file

    model = build_model(cfg, encoder_dir=str(source_dir / "encoder"))
    model.load_state_dict(load_file(source_dir / "model.safetensors"), strict=True)
    if checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = checkpointing
    model.to(device)
    model.train()
    return model


def param_groups(model: Any, lr_encoder: float, lr_head: float) -> list[dict[str, Any]]:
    enc = [param for name, param in model.named_parameters() if "encoder." in name]
    head = [param for name, param in model.named_parameters() if "encoder." not in name]
    return [{"params": enc, "lr": lr_encoder}, {"params": head, "lr": lr_head}]


def _forward(model: Any, batch: dict[str, Any], device: Any, autocast: bool) -> tuple[Any, Any]:
    import torch

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        return model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["marker_pos"].to(device),
            batch["marker_mask"].to(device),
            batch["qtype"].to(device),
        )


def choice_ce(
    logits: Any, target: Any, mask: Any, *, label_smoothing: float = 0.0, class_weight: Any = None
) -> Any:
    """Soft cross-entropy over each row's options.

    ``label_smoothing`` moves that share of the target evenly over the row's own options. ``class_weight`` is one
    weight per row (the weight of its reference label); the loss is then ``sum(w * ce) / sum(w)``, as torch's
    weighted cross-entropy. The defaults are the plain mean.
    """
    import torch

    if label_smoothing:
        k = mask.sum(-1, keepdim=True).float()
        target = (1.0 - label_smoothing) * target + label_smoothing * mask.float() / k
    ce = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1)
    if class_weight is None:
        return ce.mean()
    weight = class_weight.to(ce.device, ce.dtype)
    return (weight * ce).sum() / weight.sum()


def rlcd_loss(
    model: Any,
    batch: dict[str, Any],
    device: Any,
    *,
    sigma: float,
    group_size: int = 4,
    generator: Any = None,
    autocast: bool = True,
    label_smoothing: float = 0.0,
    class_weight: Any = None,
) -> tuple[Any, Any, Any]:
    """Noisy-logit policy gradient plus soft cross-entropy for one micro-batch. Returns ``(loss, ce, reward)``.

    ``label_smoothing`` and ``class_weight`` (one weight per row) change the cross-entropy term only; see ``choice_ce``.
    """
    import torch
    from laya.common import proper_reward

    logits, act = _forward(model, batch, device, autocast)
    logits = logits.float()
    mask = batch["marker_mask"].to(device)
    k = mask.sum(-1, keepdim=True).float()
    target = batch["target"].to(device)
    noise = torch.randn((group_size,) + logits.shape, device=device, generator=generator) * sigma * mask
    noise = (noise - noise.sum(-1, keepdim=True) / k) * mask
    noisy = logits.detach().unsqueeze(0) + noise
    reported = torch.softmax(noisy.masked_fill(~mask, -1e4), -1)
    with torch.no_grad():
        reward = proper_reward(
            reported, target.unsqueeze(0), batch["qtype"].to(device), mask, w_sph=0.75, w_rps=1.0
        )
        advantage = reward - reward.mean(0, keepdim=True)
        advantage = advantage / (advantage.std() + 1e-6)
    logp = -(((noisy - logits.unsqueeze(0)) ** 2) * mask).sum(-1) / (2 * sigma**2)
    loss_rl = -(advantage * logp).mean()
    loss_ce = choice_ce(logits, target, mask, label_smoothing=label_smoothing, class_weight=class_weight)
    return loss_rl + loss_ce + 0.0 * act.sum(), loss_ce, reward


def choice_logits(
    model: Any,
    items: list[dict[str, Any]],
    pad_id: int,
    device: Any,
    *,
    autocast: bool = True,
    batch_size: int = 16,
) -> list[Any]:
    """Option logits without gradients, one numpy row per item."""
    import torch

    out: list[Any] = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            logits, _act = _forward(model, collate_train_batch(chunk, pad_id), device, autocast)
            rows_np = logits.float().cpu().numpy()
            out.extend(rows_np[index, : len(item["markers"])] for index, item in enumerate(chunk))
    return out


def calibrate(
    model: Any,
    items: list[dict[str, Any]],
    pad_id: int,
    cfg: dict[str, Any],
    device: Any,
    *,
    autocast: bool = True,
) -> list[float]:
    """Per-type temperatures: the choice one fitted on ``items``, the others inherited from ``cfg``."""
    from laya.common import QTYPES

    model.eval()
    choice = [item for item in items if int(item["qtype"]) == int(QTYPES["choice"])]
    logits = choice_logits(model, choice, pad_id, device, autocast=autocast)
    choice_temp = _fit_one_temp([(row, item["target"]) for row, item in zip(logits, choice, strict=False)])
    return [choice_temp, float(cfg["temperature"][1]), float(cfg["temperature"][2])]


def fit_laya(
    *,
    dataset_id: str,
    source_dir: Path,
    output_dir: Path,
    epochs: int = 2,
    micro_batch: int = 8,
    grad_accum: int = 8,
    limit: int | None = None,
    root: Path | None = None,
    rows: list[dict[str, Any]] | None = None,
    build_items: Callable[[list[dict[str, Any]], Any, dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Train on the train split and write weights under output_dir. Does not score gold.

    `rows` and `build_items` let a caller fit on generated rows (the Snake demonstrations) with its own prompt layout.
    """
    import torch

    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if output_dir.resolve() == source_dir.resolve():
        raise ValueError("refusing to overwrite the source checkpoint")
    if not torch.cuda.is_available():
        raise ValueError("Laya fine-tune needs a CUDA device")

    if rows is None:
        rows = load_split(dataset_id, "train", root)
    if limit is not None:
        rows = rows[:limit]
    tok, cfg = load_source(source_dir)
    items = (build_items or choice_items)(rows, tok, cfg)
    if len(items) < 20:
        raise ValueError(f"{dataset_id} train produced {len(items)} choice items")
    calib_idx, train_idx = holdout_indexes(len(items))
    calib_items = [items[index] for index in calib_idx]
    train_items = [items[index] for index in train_idx]
    calib_total = len(calib_items)
    calib_items = unseen_calibration(calib_items, train_items)
    if len(calib_items) < 10:
        raise ValueError(f"only {len(calib_items)} calibration rows are unseen in training")

    device = torch.device("cuda")
    model = load_model(cfg, source_dir, device)
    optimizer = torch.optim.AdamW(param_groups(model, 2.5e-5, 1.0e-4), weight_decay=0.01)
    updates = max(1, (len(train_items) // (micro_batch * grad_accum)) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=1e-6)
    started = time.time()
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        random.Random(42 + epoch).shuffle(train_items)
        sigma = noise_sigma(epoch, epochs)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0
        accum = 0
        for start in range(0, len(train_items), micro_batch):
            chunk = train_items[start : start + micro_batch]
            if not chunk:
                continue
            batch = collate_train_batch(chunk, tok.pad_token_id)
            full_loss, _ce, reward = rlcd_loss(model, batch, device, sigma=sigma)
            loss = full_loss / grad_accum
            loss.backward()
            accum += 1
            if accum % grad_accum == 0 or start + micro_batch >= len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.item()) * grad_accum
            n_batches += 1
            if n_batches % 50 == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} step {n_batches} "
                    f"loss {epoch_loss / n_batches:.4f} reward {float(reward.mean()):.3f}",
                    flush=True,
                )
        record = {
            "epoch": epoch + 1,
            "loss": epoch_loss / max(1, n_batches),
            "seconds": time.time() - started,
        }
        history.append(record)
        print(f"epoch {epoch + 1}/{epochs} loss {record['loss']:.4f}", flush=True)

    temperature = calibrate(model, calib_items, tok.pad_token_id, cfg, device)
    _save_checkpoint(model, tok, cfg, output_dir, temperature=temperature, model_name=output_dir.name)
    summary = {
        "dataset_id": dataset_id,
        "split": "train",
        "items": len(items),
        "train_items": len(train_items),
        "calib_items": len(calib_items),
        "calib_dropped_seen": calib_total - len(calib_items),
        "epochs": epochs,
        "temperature": temperature,
        "history": history,
        "output_dir": str(output_dir),
        "seconds": time.time() - started,
    }
    (output_dir / "fit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Laya on a lab train split and save weights.")
    parser.add_argument("--dataset", default="bitext-category")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--name",
        default="laya-bitext",
        help="folder under models/ to write; the source laya is never overwritten",
    )
    args = parser.parse_args()
    lab = ensure_data_layout(data_root())
    summary = fit_laya(
        dataset_id=args.dataset,
        source_dir=lab / "models" / "laya",
        output_dir=lab / "models" / args.name,
        epochs=args.epochs,
        limit=args.limit,
    )
    print(
        json.dumps(
            {key: summary[key] for key in ("items", "train_items", "calib_items", "temperature", "seconds")}
        )
    )


if __name__ == "__main__":
    main()
