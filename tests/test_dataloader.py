from __future__ import annotations

import numpy as np
import torch

from kuzushiji_det_gnn.data.dataset import KuzushijiPageDataset, collate_pages
from kuzushiji_det_gnn.data.pseudo_layout import (
    ROLE_COL_END,
    ROLE_COL_MID,
    ROLE_COL_START,
    ROLE_SINGLE_CHAR,
    extract_page_graph_annotation,
)
from kuzushiji_det_gnn.data.splits import assign_book_splits
from kuzushiji_det_gnn.data.targets import build_centernet_targets_gpu


def _make_dummy_record(book_id: str, with_cols: bool = True, with_segs: bool = True) -> dict:
    # Two vertical columns: right column (x=400, 3 chars), left column (x=200, 2 chars)
    bboxes = [
        [400.0, 100.0, 40.0, 50.0],
        [402.0, 160.0, 40.0, 50.0],
        [398.0, 220.0, 40.0, 50.0],
        [200.0, 110.0, 40.0, 50.0],
        [202.0, 170.0, 40.0, 50.0],
    ]
    rec = {
        "book_id": book_id,
        "image_id": f"{book_id}_001",
        "width": 600,
        "height": 900,
        "objects": {"bbox": bboxes},
        "columns": {"bbox": [], "column_id": [], "char_ids": [], "segment_id": []},
        "segments": {"bbox": [], "segment_id": [], "column_ids": []},
    }
    if with_cols:
        rec["columns"] = {
            "bbox": [[398.0, 100.0, 44.0, 170.0], [200.0, 110.0, 42.0, 110.0]],
            "column_id": ["COL0001", "COL0002"],
            "char_ids": [["C0001", "C0002", "C0003"], ["C0004", "C0005"]],
            "segment_id": ["SEG0001", "SEG0002"] if with_segs else ["", ""],
        }
    if with_segs and with_cols:
        rec["segments"] = {
            "bbox": [[398.0, 100.0, 44.0, 170.0], [200.0, 110.0, 42.0, 110.0]],
            "segment_id": ["SEG0001", "SEG0002"],
            "column_ids": [["COL0001"], ["COL0002"]],
        }
    return rec


def test_book_level_split_has_no_leakage() -> None:
    records = []
    for i in range(15):
        bid = f"book_{i:02d}"
        records.append(_make_dummy_record(bid, with_cols=(i % 2 == 0), with_segs=(i % 3 == 0)))
        records.append(_make_dummy_record(bid, with_cols=(i % 2 == 0), with_segs=(i % 3 == 0)))

    split_map = assign_book_splits(records, val_books=3, test_books=3, seed=42)
    assert len(split_map) == 15
    assert sum(1 for v in split_map.values() if v == "val") == 3
    assert sum(1 for v in split_map.values() if v == "test") == 3
    assert sum(1 for v in split_map.values() if v == "train") == 9


def test_extract_exact_and_pseudo_columns() -> None:
    rec_exact = _make_dummy_record("b1", with_cols=True, with_segs=True)
    ann = extract_page_graph_annotation(rec_exact)
    assert ann.has_exact_cols and ann.has_segs
    assert ann.bboxes.shape == (5, 4)
    assert ann.col_bboxes.shape == (2, 4)
    assert ann.char_next.tolist() == [1, 2, -1, 4, -1]
    assert ann.char_role.tolist() == [ROLE_COL_START, ROLE_COL_MID, ROLE_COL_END, ROLE_COL_START, ROLE_COL_END]
    assert ann.col_seg_id.tolist() == [0, 1]

    # Pseudo-column recovery when `columns` is empty
    rec_pseudo = _make_dummy_record("b2", with_cols=False, with_segs=False)
    ann_p = extract_page_graph_annotation(rec_pseudo)
    assert not ann_p.has_exact_cols and not ann_p.has_segs
    assert ann_p.col_bboxes.shape == (2, 4)
    assert ann_p.char_next.tolist() == [1, 2, -1, 4, -1]

    # Single-char column role
    rec_single = _make_dummy_record("b3", with_cols=False, with_segs=False)
    rec_single["objects"]["bbox"] = [[100.0, 100.0, 40.0, 50.0]]
    ann_s = extract_page_graph_annotation(rec_single)
    assert ann_s.char_role.tolist() == [ROLE_SINGLE_CHAR]


def test_dataset_synthetic_spread_and_collate() -> None:
    entries = []
    for i in range(2):
        rec = _make_dummy_record("book_a", with_cols=True, with_segs=True)
        ann = extract_page_graph_annotation(rec)
        entries.append(
            {
                "image_id": f"p{i}",
                "book_id": "book_a",
                "image_tensor": torch.randint(0, 255, (3, 256, 160), dtype=torch.uint8),
                "width": 160,
                "height": 256,
                "bboxes": torch.from_numpy(ann.bboxes * (256.0 / 900.0)),
                "char_next": torch.from_numpy(ann.char_next),
                "char_role": torch.from_numpy(ann.char_role),
                "char_col_id": torch.from_numpy(ann.char_col_id),
                "col_bboxes": torch.from_numpy(ann.col_bboxes * (256.0 / 900.0)),
                "col_start_idx": torch.from_numpy(ann.col_start_idx),
                "col_end_idx": torch.from_numpy(ann.col_end_idx),
                "col_seg_id": torch.from_numpy(ann.col_seg_id),
                "has_exact_cols": True,
                "has_segs": True,
            }
        )

    ds = KuzushijiPageDataset(
        cache_dir=".",
        split="train",
        long_side=256,
        synthetic_spread_prob=1.0,  # Force spread merge on idx=0
        entries_override=entries,
    )
    spread_sample = ds[0]
    assert len(spread_sample["bboxes"]) == 10
    assert len(spread_sample["col_bboxes"]) == 4
    # Right page chars (0..4) come before left page chars (5..9)
    assert spread_sample["char_next"].tolist() == [1, 2, -1, 4, -1, 6, 7, -1, 9, -1]

    batch = collate_pages([spread_sample, ds[1]], pad_divisor=32, char_bucket_multiple=64, col_bucket_multiple=16)
    assert batch["images"].shape[2] % 32 == 0 and batch["images"].shape[3] % 32 == 0
    assert batch["bboxes"].shape == (2, 64, 4)
    assert batch["col_bboxes"].shape == (2, 16, 4)

    # Vectorized CenterNet target check
    fh, fw = batch["images"].shape[2] // 4, batch["images"].shape[3] // 4
    tgts = build_centernet_targets_gpu(batch["bboxes"], batch["char_mask"], fh, fw, stride=4)
    assert tgts["heatmap"].shape == (2, 1, fh, fw)
    assert torch.isclose(tgts["heatmap"].max(), torch.tensor(1.0))
