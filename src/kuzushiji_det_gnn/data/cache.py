from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from kuzushiji_det_gnn.config import DataConfig, load_config
from kuzushiji_det_gnn.data.pseudo_layout import extract_page_graph_annotation
from kuzushiji_det_gnn.data.splits import assign_book_splits


def _resize_and_save_image(
    image: Image.Image,
    out_path: Path,
    long_side: int,
    jpeg_quality: int = 92,
) -> tuple[int, int, float]:
    """Resize page once upfront to eliminate CPU decoding/resizing bottlenecks."""
    orig_w, orig_h = image.size
    scale = long_side / float(max(orig_w, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    if image.mode != "RGB":
        image = image.convert("RGB")
    if scale < 1.0:
        resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    elif scale > 1.0:
        resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    else:
        resized = image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    resized.save(out_path, format="JPEG", quality=jpeg_quality, optimize=False)
    return new_w, new_h, scale


def prepare_cache(cfg: DataConfig, jpeg_quality: int = 92, max_samples: int | None = None) -> Path:
    """Download HF dataset, pre-resize images, and save compact binary index.pt."""
    from datasets import load_dataset

    cache_dir = Path(cfg.cache_dir)
    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg.dataset_name, split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    # Read lightweight metadata columns first for deterministic book-level split
    meta_ds = ds.remove_columns(["image"])
    meta_records = [meta_ds[i] for i in range(len(meta_ds))]
    split_map = assign_book_splits(
        meta_records,
        val_books=cfg.val_books,
        test_books=cfg.test_books,
        seed=cfg.split_seed,
    )

    entries: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for i in tqdm(range(len(ds)), desc=f"Caching resized ({cfg.long_side}px) pages"):
        row = ds[i]
        image_id = str(row["image_id"])
        book_id = str(row["book_id"])
        split = split_map[book_id]

        rel_img_path = f"images/{book_id}/{image_id}.jpg"
        abs_img_path = cache_dir / rel_img_path
        if abs_img_path.exists():
            with Image.open(abs_img_path) as im:
                new_w, new_h = im.size
            scale = new_w / float(row["width"])
        else:
            new_w, new_h, scale = _resize_and_save_image(
                row["image"], abs_img_path, cfg.long_side, jpeg_quality=jpeg_quality
            )

        ann = extract_page_graph_annotation(row)
        scaled_bboxes = ann.bboxes * scale
        scaled_col_bboxes = ann.col_bboxes * scale

        # Clamp safely to resized image bounds
        if len(scaled_bboxes) > 0:
            scaled_bboxes[:, 0] = np.clip(scaled_bboxes[:, 0], 0.0, new_w - 1.0)
            scaled_bboxes[:, 1] = np.clip(scaled_bboxes[:, 1], 0.0, new_h - 1.0)
            scaled_bboxes[:, 2] = np.clip(scaled_bboxes[:, 2], 1.0, new_w - scaled_bboxes[:, 0])
            scaled_bboxes[:, 3] = np.clip(scaled_bboxes[:, 3], 1.0, new_h - scaled_bboxes[:, 1])
        if len(scaled_col_bboxes) > 0:
            scaled_col_bboxes[:, 0] = np.clip(scaled_col_bboxes[:, 0], 0.0, new_w - 1.0)
            scaled_col_bboxes[:, 1] = np.clip(scaled_col_bboxes[:, 1], 0.0, new_h - 1.0)
            scaled_col_bboxes[:, 2] = np.clip(scaled_col_bboxes[:, 2], 1.0, new_w - scaled_col_bboxes[:, 0])
            scaled_col_bboxes[:, 3] = np.clip(scaled_col_bboxes[:, 3], 1.0, new_h - scaled_col_bboxes[:, 1])

        entries[split].append(
            {
                "image_id": image_id,
                "book_id": book_id,
                "image_path": rel_img_path,
                "width": new_w,
                "height": new_h,
                "orig_width": int(row["width"]),
                "orig_height": int(row["height"]),
                "scale": float(scale),
                "bboxes": torch.from_numpy(scaled_bboxes),
                "char_next": torch.from_numpy(ann.char_next),
                "char_role": torch.from_numpy(ann.char_role),
                "char_col_id": torch.from_numpy(ann.char_col_id),
                "col_bboxes": torch.from_numpy(scaled_col_bboxes),
                "col_start_idx": torch.from_numpy(ann.col_start_idx),
                "col_end_idx": torch.from_numpy(ann.col_end_idx),
                "col_seg_id": torch.from_numpy(ann.col_seg_id),
                "has_exact_cols": bool(ann.has_exact_cols),
                "has_segs": bool(ann.has_segs),
            }
        )

    # Sort pages within each split by (book_id, image_id) so adjacent pages can form synthetic spreads
    for sp in entries:
        entries[sp].sort(key=lambda x: (x["book_id"], x["image_id"]))

    index_path = cache_dir / "index.pt"
    torch.save({"long_side": cfg.long_side, "splits": entries, "book_splits": split_map}, index_path)
    summary = {sp: len(v) for sp, v in entries.items()}
    (cache_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Cache built at {index_path}: {summary}")
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-resize and cache Kuzushiji COCO dataset")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    args = parser.parse_args()

    cfg = load_config(args.config)
    prepare_cache(cfg.data, jpeg_quality=args.jpeg_quality, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
