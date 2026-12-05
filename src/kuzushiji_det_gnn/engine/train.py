from __future__ import annotations

import argparse
import functools
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kuzushiji_det_gnn.config import ExperimentConfig, load_config
from kuzushiji_det_gnn.data.dataset import KuzushijiPageDataset, collate_pages
from kuzushiji_det_gnn.models.full_model import KuzushijiDetGNN
from kuzushiji_det_gnn.models.losses import KuzushijiMultiTaskLoss


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    model: torch.nn.Module,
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

        # Stage-2 char-next accuracy
        if "next_logits" in outputs and batch["char_mask"].any():
            pred_next = outputs["next_logits"].argmax(dim=-1)  # (B, N) in 0..K
            knn_idx = outputs["knn_idx"]
            knn_valid = outputs["knn_valid"]
            gt_next = batch["char_next"]
            k = knn_idx.shape[-1]
            matches = (knn_idx == gt_next.unsqueeze(-1)) & knn_valid
            has_match = matches.any(dim=-1)
            matched_pos = matches.float().argmax(dim=-1)
            is_eoc = (gt_next == -1) & batch["char_mask"]
            valid = (is_eoc | (has_match & batch["char_mask"]))
            tgt = torch.where(is_eoc, torch.full_like(matched_pos, k), matched_pos)
            char_correct += int(((pred_next == tgt) & valid).sum().item())
            char_total += int(valid.sum().item())

        # Stage-3 col-next accuracy
        if "col_trans_logits" in outputs and batch["col_mask"].any():
            pred_col = outputs["col_trans_logits"].argmax(dim=-1)  # (B, M+1)
            bsz, m_max = batch["col_mask"].shape
            for b in range(bsz):
                m_b = int(batch["col_mask"][b].sum().item())
                if m_b == 0:
                    continue
                if int(pred_col[b, 0].item()) == 0:
                    col_correct += 1
                col_total += 1
                for c in range(m_b - 1):
                    if int(pred_col[b, c + 1].item()) == c + 1:
                        col_correct += 1
                    col_total += 1
                if int(pred_col[b, m_b].item()) == m_max:
                    col_correct += 1
                col_total += 1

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
        torch.backends.cudnn.benchmark = True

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

    model = KuzushijiDetGNN(cfg.model).to(device)
    if cfg.train.use_channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    raw_model = model
    if cfg.train.use_compile and device.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")

    criterion = KuzushijiMultiTaskLoss(weights=cfg.train.loss_weights, stride=cfg.model.det_stride)

    backbone_params = list(raw_model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in raw_model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.train.lr * cfg.train.backbone_lr_scale},
            {"params": head_params, "lr": cfg.train.lr},
        ],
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
        model.train()
        t0 = time.perf_counter()
        # 2-stage schedule: low jitter during early detector warmup, full jitter afterwards
        box_jitter = 0.02 if epoch <= cfg.train.warmup_det_epochs else cfg.train.gt_box_jitter
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = _move_batch(batch, device, channels_last=cfg.train.use_channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                outputs = model(batch, run_gnn=True, box_jitter=box_jitter)
                losses = criterion(outputs, batch, compute_gnn_loss=True)
                loss = losses["loss"] / float(cfg.train.grad_accum_steps)

            loss.backward()
            running_loss += float(losses["loss"].item())

            if step % cfg.train.grad_accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.train.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate(
            model=model,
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
