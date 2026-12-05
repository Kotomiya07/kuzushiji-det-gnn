from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from kuzushiji_det_gnn.config import ExperimentConfig, load_config
from kuzushiji_det_gnn.data.dataset import AspectGroupedBatchSampler, KuzushijiPageDataset, collate_pages
from kuzushiji_det_gnn.models.full_model import HybridCompiledDetGNN, KuzushijiDetGNN
from kuzushiji_det_gnn.models.losses import KuzushijiMultiTaskLoss


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Lightweight Exponential Moving Average for stable validation & inference checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)


def _build_optimizer(
    model: KuzushijiDetGNN,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
    fused: bool,
) -> torch.optim.Optimizer:
    """Separate backbone/head LRs and exclude 1D/bias params from weight decay (sumi-ocr style)."""
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    groups = [
        {"params": [], "lr": lr * backbone_lr_scale, "weight_decay": weight_decay},
        {"params": [], "lr": lr * backbone_lr_scale, "weight_decay": 0.0},
        {"params": [], "lr": lr, "weight_decay": weight_decay},
        {"params": [], "lr": lr, "weight_decay": 0.0},
    ]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = id(p) in backbone_ids
        no_decay = p.ndim <= 1 or name.endswith(".bias")
        idx = (0 if is_bb else 2) + (1 if no_decay else 0)
        groups[idx]["params"].append(p)
    groups = [g for g in groups if len(g["params"]) > 0]
    return torch.optim.AdamW(groups, fused=fused)


def _move_batch(batch: dict, device: torch.device, channels_last: bool) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k == "images" and channels_last and v.ndim == 4:
                out[k] = v.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate(
    model: nn.Module,
    criterion: KuzushijiMultiTaskLoss,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    use_channels_last: bool,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    steps = 0
    char_correct, char_total = 0, 0
    col_correct, col_total = 0, 0

    amp_enabled = use_bf16 and device.type == "cuda"
    for batch in loader:
        batch = _move_batch(batch, device, channels_last=use_channels_last)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(batch, run_gnn=True, box_jitter=0.0)
            losses = criterion(outputs, batch, compute_gnn_loss=True)

        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())
        steps += 1

        if "next_logits" in outputs and batch["char_mask"].any():
            pred_next = outputs["next_logits"].argmax(dim=-1)
            knn_idx = outputs["knn_idx"]
            knn_valid = outputs["knn_valid"]
            gt_next = batch["char_next"]
            k = knn_idx.shape[-1]
            matches = (knn_idx == gt_next.unsqueeze(-1)) & knn_valid
            has_match = matches.any(dim=-1)
            matched_pos = matches.float().argmax(dim=-1)
            is_eoc = (gt_next == -1) & batch["char_mask"]
            valid = is_eoc | (has_match & batch["char_mask"])
            tgt = torch.where(is_eoc, torch.full_like(matched_pos, k), matched_pos)
            char_correct += int(((pred_next == tgt) & valid).sum().item())
            char_total += int(valid.sum().item())

        if "col_trans_logits" in outputs:
            pred_col = outputs["col_trans_logits"].argmax(dim=-1)
            col_targets = batch["col_targets"]
            valid_c = col_targets != -100
            col_correct += int(((pred_col == col_targets) & valid_c).sum().item())
            col_total += int(valid_c.sum().item())

    metrics = {k: v / max(1, steps) for k, v in totals.items()}
    metrics["val_char_next_acc"] = char_correct / max(1, char_total)
    metrics["val_col_next_acc"] = col_correct / max(1, col_total)
    return metrics


def train(cfg: ExperimentConfig) -> Path:
    _set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Keep cudnn.benchmark=False on dynamic shapes (sumi-ocr C8 finding: avoids multi-min stalls)
        torch.backends.cudnn.benchmark = bool(cfg.train.cudnn_benchmark)

    train_ds = KuzushijiPageDataset(
        cache_dir=cfg.data.cache_dir,
        split="train",
        long_side=cfg.data.long_side,
        synthetic_spread_prob=cfg.data.synthetic_spread_prob,
        pseudo_col_loss_weight=cfg.data.pseudo_col_loss_weight,
        max_chars=cfg.data.max_chars,
        max_cols=cfg.data.max_cols,
    )
    val_ds = KuzushijiPageDataset(
        cache_dir=cfg.data.cache_dir,
        split="val",
        long_side=cfg.data.long_side,
        synthetic_spread_prob=0.0,
        pseudo_col_loss_weight=1.0,
        max_chars=cfg.data.max_chars,
        max_cols=cfg.data.max_cols,
    )

    collate_fn = functools.partial(
        collate_pages,
        pad_divisor=cfg.data.pad_divisor,
        char_bucket_multiple=cfg.data.char_bucket_multiple,
        col_bucket_multiple=cfg.data.col_bucket_multiple,
    )
    use_workers = cfg.data.num_workers > 0

    batch_sampler = None
    if cfg.data.use_aspect_grouped_sampler:
        batch_sampler = AspectGroupedBatchSampler(
            train_ds.entries,
            batch_size=cfg.train.batch_size,
            group_factor=cfg.data.sampler_group_factor,
            drop_last=True,
            seed=cfg.train.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=cfg.data.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=use_workers,
            prefetch_factor=cfg.data.prefetch_factor if use_workers else None,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=use_workers,
            prefetch_factor=cfg.data.prefetch_factor if use_workers else None,
            collate_fn=collate_fn,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=use_workers,
        prefetch_factor=cfg.data.prefetch_factor if use_workers else None,
        collate_fn=collate_fn,
    )

    raw_model = KuzushijiDetGNN(cfg.model).to(device)
    if cfg.train.use_channels_last and device.type == "cuda":
        raw_model.backbone = raw_model.backbone.to(memory_format=torch.channels_last)
        raw_model.det_head = raw_model.det_head.to(memory_format=torch.channels_last)

    ema = ModelEMA(raw_model, decay=cfg.train.ema_decay) if cfg.train.ema_decay > 0.0 else None

    if cfg.train.compile_mode == "hybrid" and device.type == "cuda":
        train_model: nn.Module = HybridCompiledDetGNN(
            raw_model, compile_gnn=True, channels_last_conv=cfg.train.use_channels_last
        )
    elif cfg.train.compile_mode == "full" and device.type == "cuda":
        train_model = torch.compile(raw_model, dynamic=True)
    else:
        train_model = raw_model

    criterion = KuzushijiMultiTaskLoss(weights=cfg.train.loss_weights, stride=cfg.model.det_stride)
    optimizer = _build_optimizer(
        raw_model,
        lr=cfg.train.lr,
        backbone_lr_scale=cfg.train.backbone_lr_scale,
        weight_decay=cfg.train.weight_decay,
        fused=(device.type == "cuda"),
    )

    total_steps = max(1, (len(train_loader) // cfg.train.grad_accum_steps) * cfg.train.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = math.inf
    amp_enabled = cfg.train.use_bf16 and device.type == "cuda"

    for epoch in range(1, cfg.train.epochs + 1):
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch)
        raw_model.train()
        t0 = time.perf_counter()
        box_jitter = 0.02 if epoch <= cfg.train.warmup_det_epochs else cfg.train.gt_box_jitter
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = _move_batch(batch, device, channels_last=cfg.train.use_channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = train_model(batch, run_gnn=True, box_jitter=box_jitter)
                losses = criterion(outputs, batch, compute_gnn_loss=True)
                loss = losses["loss"] / float(cfg.train.grad_accum_steps)

            loss.backward()
            running_loss += float(losses["loss"].item())

            if step % cfg.train.grad_accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.train.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(raw_model)

        train_loss = running_loss / max(1, len(train_loader))
        eval_model = ema.ema if ema is not None else raw_model
        val_metrics = evaluate(
            model=eval_model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            use_bf16=cfg.train.use_bf16,
            use_channels_last=cfg.train.use_channels_last,
        )
        elapsed = time.perf_counter() - t0
        log_row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_char_next_acc": round(val_metrics["val_char_next_acc"], 4),
            "val_col_next_acc": round(val_metrics["val_col_next_acc"], 4),
            "sec": round(elapsed, 1),
        }
        print(json.dumps(log_row), flush=True)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema.ema.state_dict() if ema is not None else None,
            "metrics": val_metrics,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(ckpt, out_dir / "best.pt")

    return out_dir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train KuzushijiDetGNN")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
