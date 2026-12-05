from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.io import ImageReadMode, read_image

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _ceil_to_multiple(x: int, m: int) -> int:
    return max(m, ((x + m - 1) // m) * m)


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    """Fast C++ libjpeg decode via torchvision.io.read_image (3-5x faster than PIL)."""
    try:
        return read_image(str(path), mode=ImageReadMode.RGB)  # uint8 (3, H, W)
    except Exception:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class AspectGroupedBatchSampler(Sampler[list[int]]):
    """Group pages by (aspect_ratio, char_count) within mega-batches to minimize padding waste.

    Inspired by sumi-ocr's LengthGroupedBatchSampler: preserves stochasticity across epochs
    while keeping batch shapes tight for low padding overhead and minimal compile guards.
    """

    def __init__(
        self,
        entries: list[dict[str, Any]],
        batch_size: int,
        group_factor: int = 32,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.group_factor = max(1, group_factor)
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self.sort_keys = [
            (round(float(e["width"]) / max(1.0, float(e["height"])), 1), len(e["bboxes"]))
            for e in entries
        ]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n = len(self.sort_keys)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        n = len(self.sort_keys)
        perm = rng.permutation(n).tolist()

        mega = self.batch_size * self.group_factor
        batches: list[list[int]] = []
        for start in range(0, n, mega):
            chunk = perm[start : start + mega]
            chunk.sort(key=lambda idx: self.sort_keys[idx])
            for b_start in range(0, len(chunk), self.batch_size):
                batch = chunk[b_start : b_start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        order = rng.permutation(len(batches)).tolist()
        for idx in order:
            yield batches[idx]


def _merge_synthetic_spread(
    right_img: torch.Tensor,
    right_item: dict[str, Any],
    left_img: torch.Tensor,
    left_item: dict[str, Any],
    long_side: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Combine two portrait pages into a traditional right-to-left Japanese spread."""
    _, hr, wr = right_img.shape
    _, hl, wl = left_img.shape
    h_comb = max(hr, hl)
    w_comb = wl + wr

    canvas = torch.zeros((3, h_comb, w_comb), dtype=torch.uint8)
    canvas[:, :hl, :wl] = left_img
    canvas[:, :hr, wl : wl + wr] = right_img

    scale = long_side / float(max(w_comb, h_comb))
    new_h = max(1, int(round(h_comb * scale)))
    new_w = max(1, int(round(w_comb * scale)))
    if abs(scale - 1.0) > 1e-4:
        canvas_f = torch.nn.functional.interpolate(
            canvas.unsqueeze(0).float(),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).to(torch.uint8)
    else:
        canvas_f = canvas

    rb = right_item["bboxes"].clone()
    if len(rb) > 0:
        rb[:, 0] += float(wl)
    lb = left_item["bboxes"].clone()

    nr = len(rb)
    mr = len(right_item["col_bboxes"])

    bboxes = torch.cat([rb, lb], dim=0) * scale
    char_next_l = left_item["char_next"].clone()
    char_next_l = torch.where(char_next_l >= 0, char_next_l + nr, char_next_l)
    char_next = torch.cat([right_item["char_next"], char_next_l], dim=0)
    char_role = torch.cat([right_item["char_role"], left_item["char_role"]], dim=0)
    char_col_id = torch.cat([right_item["char_col_id"], left_item["char_col_id"] + mr], dim=0)

    rcb = right_item["col_bboxes"].clone()
    if len(rcb) > 0:
        rcb[:, 0] += float(wl)
    lcb = left_item["col_bboxes"].clone()
    col_bboxes = torch.cat([rcb, lcb], dim=0) * scale

    col_start_idx = torch.cat([right_item["col_start_idx"], left_item["col_start_idx"] + nr], dim=0)
    col_end_idx = torch.cat([right_item["col_end_idx"], left_item["col_end_idx"] + nr], dim=0)

    has_segs = bool(right_item["has_segs"] and left_item["has_segs"])
    if has_segs:
        rseg = right_item["col_seg_id"]
        lseg = left_item["col_seg_id"]
        r_max = int(rseg.max().item()) + 1 if len(rseg) > 0 and (rseg >= 0).any() else 0
        lseg_shifted = torch.where(lseg >= 0, lseg + r_max, lseg)
        col_seg_id = torch.cat([rseg, lseg_shifted], dim=0)
    else:
        col_seg_id = torch.full((len(col_bboxes),), -1, dtype=torch.int64)

    merged = {
        "image_id": f"{right_item['image_id']}__spread__{left_item['image_id']}",
        "book_id": right_item["book_id"],
        "width": new_w,
        "height": new_h,
        "bboxes": bboxes,
        "char_next": char_next,
        "char_role": char_role,
        "char_col_id": char_col_id,
        "col_bboxes": col_bboxes,
        "col_start_idx": col_start_idx,
        "col_end_idx": col_end_idx,
        "col_seg_id": col_seg_id,
        "has_exact_cols": bool(right_item["has_exact_cols"] and left_item["has_exact_cols"]),
        "has_segs": has_segs,
    }
    return canvas_f, merged


class KuzushijiPageDataset(Dataset):
    """High-throughput dataset reading pre-resized pages + pre-computed graph labels."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str = "train",
        long_side: int = 1536,
        synthetic_spread_prob: float = 0.25,
        pseudo_col_loss_weight: float = 0.5,
        max_chars: int = 1280,
        max_cols: int = 128,
        entries_override: list[dict[str, Any]] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.long_side = long_side
        self.synthetic_spread_prob = synthetic_spread_prob if split == "train" else 0.0
        self.pseudo_col_loss_weight = pseudo_col_loss_weight
        self.max_chars = max_chars
        self.max_cols = max_cols

        if entries_override is not None:
            self.entries = entries_override
        else:
            index_data = torch.load(self.cache_dir / "index.pt", map_location="cpu", weights_only=False)
            self.entries = index_data["splits"][split]

        self.next_same_book: dict[int, int] = {}
        for i in range(len(self.entries) - 1):
            if self.entries[i]["book_id"] == self.entries[i + 1]["book_id"]:
                self.next_same_book[i] = i + 1

    def __len__(self) -> int:
        return len(self.entries)

    def _get_image(self, item: dict[str, Any]) -> torch.Tensor:
        if "image_tensor" in item:
            return item["image_tensor"]
        return _load_rgb_tensor(self.cache_dir / item["image_path"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.entries[idx]
        img = self._get_image(item)

        if (
            self.synthetic_spread_prob > 0.0
            and idx in self.next_same_book
            and img.shape[2] <= img.shape[1]
            and torch.rand(1).item() < self.synthetic_spread_prob
        ):
            nxt = self.entries[self.next_same_book[idx]]
            nxt_img = self._get_image(nxt)
            if nxt_img.shape[2] <= nxt_img.shape[1]:
                img, item = _merge_synthetic_spread(img, item, nxt_img, nxt, self.long_side)

        img_f = img.float().div_(255.0)
        if self.split == "train":
            alpha = 0.85 + 0.30 * float(torch.rand(1).item())
            beta = -0.06 + 0.12 * float(torch.rand(1).item())
            img_f = (img_f * alpha + beta).clamp_(0.0, 1.0)
        img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD

        n = min(len(item["bboxes"]), self.max_chars)
        m = min(len(item["col_bboxes"]), self.max_cols)
        bboxes = item["bboxes"][:n].float()
        char_next = item["char_next"][:n].long()
        char_next = torch.where(char_next < n, char_next, torch.full_like(char_next, -1))
        char_role = item["char_role"][:n].long()
        char_col_id = item["char_col_id"][:n].long().clamp(max=max(0, m - 1))

        col_bboxes = item["col_bboxes"][:m].float()
        col_start_idx = item["col_start_idx"][:m].long().clamp(max=max(0, n - 1))
        col_end_idx = item["col_end_idx"][:m].long().clamp(max=max(0, n - 1))
        col_seg_id = item["col_seg_id"][:m].long()

        # Precompute per-page median char (w, h) on CPU to avoid GPU->CPU sync in forward
        if n > 0:
            med_w = float(bboxes[:, 2].median().clamp(min=1.0).item())
            med_h = float(bboxes[:, 3].median().clamp(min=1.0).item())
        else:
            med_w, med_h = 1.0, 1.0

        col_weight = 1.0 if item["has_exact_cols"] else self.pseudo_col_loss_weight

        return {
            "image": img_f,
            "image_id": item["image_id"],
            "width": int(img_f.shape[2]),
            "height": int(img_f.shape[1]),
            "bboxes": bboxes,
            "char_med_size": (med_w, med_h),
            "char_next": char_next,
            "char_role": char_role,
            "char_col_id": char_col_id,
            "col_bboxes": col_bboxes,
            "col_start_idx": col_start_idx,
            "col_end_idx": col_end_idx,
            "col_seg_id": col_seg_id,
            "col_weight": float(col_weight),
            "has_segs": bool(item["has_segs"]),
        }


def collate_pages(
    batch: list[dict[str, Any]],
    pad_divisor: int = 32,
    char_bucket_multiple: int = 64,
    col_bucket_multiple: int = 16,
) -> dict[str, Any]:
    """Bucket-padded collation with CPU-precomputed metadata (zero GPU->CPU syncs in training)."""
    bsz = len(batch)
    max_h = _ceil_to_multiple(max(x["height"] for x in batch), pad_divisor)
    max_w = _ceil_to_multiple(max(x["width"] for x in batch), pad_divisor)

    max_n_raw = max(len(x["bboxes"]) for x in batch)
    max_m_raw = max(len(x["col_bboxes"]) for x in batch)
    max_n = _ceil_to_multiple(max(1, max_n_raw), char_bucket_multiple)
    max_m = _ceil_to_multiple(max(1, max_m_raw), col_bucket_multiple)

    images = torch.zeros((bsz, 3, max_h, max_w), dtype=torch.float32)
    img_sizes = torch.zeros((bsz, 2), dtype=torch.float32)  # (W, H)
    char_med_size = torch.ones((bsz, 2), dtype=torch.float32)  # (med_w, med_h)

    bboxes = torch.zeros((bsz, max_n, 4), dtype=torch.float32)
    char_mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    char_next = torch.full((bsz, max_n), -1, dtype=torch.long)
    char_role = torch.full((bsz, max_n), -100, dtype=torch.long)
    char_col_id = torch.full((bsz, max_n), -1, dtype=torch.long)

    col_bboxes = torch.zeros((bsz, max_m, 4), dtype=torch.float32)
    col_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    col_start_idx = torch.zeros((bsz, max_m), dtype=torch.long)
    col_end_idx = torch.zeros((bsz, max_m), dtype=torch.long)
    col_seg_id = torch.full((bsz, max_m), -1, dtype=torch.long)

    # Precomputed CPU targets for Stage-3 (eliminates GPU->CPU .item() loops in loss!)
    col_targets = torch.full((bsz, max_m + 1), -100, dtype=torch.long)
    col_rank = torch.full((bsz, max_m), -1, dtype=torch.long)

    col_weight = torch.zeros((bsz,), dtype=torch.float32)
    has_segs = torch.zeros((bsz,), dtype=torch.bool)
    image_ids: list[str] = []

    for b, x in enumerate(batch):
        h, w = x["height"], x["width"]
        images[b, :, :h, :w] = x["image"]
        img_sizes[b, 0] = float(w)
        img_sizes[b, 1] = float(h)
        char_med_size[b, 0] = float(x["char_med_size"][0])
        char_med_size[b, 1] = float(x["char_med_size"][1])
        image_ids.append(x["image_id"])

        n = len(x["bboxes"])
        if n > 0:
            bboxes[b, :n] = x["bboxes"]
            char_mask[b, :n] = True
            char_next[b, :n] = x["char_next"]
            char_role[b, :n] = x["char_role"]
            char_col_id[b, :n] = x["char_col_id"]

        m = len(x["col_bboxes"])
        if m > 0:
            col_bboxes[b, :m] = x["col_bboxes"]
            col_mask[b, :m] = True
            col_start_idx[b, :m] = x["col_start_idx"]
            col_end_idx[b, :m] = x["col_end_idx"]
            col_seg_id[b, :m] = x["col_seg_id"]

            # Precompute reading-order transition targets: BOS(0)->0, c->c+1, m-1->EOS(max_m)
            col_targets[b, 0] = 0
            if m > 1:
                col_targets[b, 1:m] = torch.arange(1, m, dtype=torch.long)
            col_targets[b, m] = max_m
            col_rank[b, :m] = torch.arange(m, dtype=torch.long)

        col_weight[b] = x["col_weight"]
        has_segs[b] = x["has_segs"]

    return {
        "images": images,
        "img_sizes": img_sizes,
        "char_med_size": char_med_size,
        "image_ids": image_ids,
        "bboxes": bboxes,
        "char_mask": char_mask,
        "char_next": char_next,
        "char_role": char_role,
        "char_col_id": char_col_id,
        "col_bboxes": col_bboxes,
        "col_mask": col_mask,
        "col_start_idx": col_start_idx,
        "col_end_idx": col_end_idx,
        "col_seg_id": col_seg_id,
        "col_targets": col_targets,
        "col_rank": col_rank,
        "col_weight": col_weight,
        "has_segs": has_segs,
    }
