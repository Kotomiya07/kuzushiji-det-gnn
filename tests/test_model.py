from __future__ import annotations

import torch

from kuzushiji_det_gnn.config import ModelConfig
from kuzushiji_det_gnn.data.dataset import KuzushijiPageDataset, collate_pages
from kuzushiji_det_gnn.data.pseudo_layout import extract_page_graph_annotation
from kuzushiji_det_gnn.models.decoder import decode_char_chains, decode_column_order_beam
from kuzushiji_det_gnn.models.full_model import KuzushijiDetGNN
from kuzushiji_det_gnn.models.losses import KuzushijiMultiTaskLoss


def _build_small_batch() -> dict:
    bboxes_raw = [
        [180.0, 20.0, 20.0, 24.0],
        [181.0, 50.0, 20.0, 24.0],
        [179.0, 80.0, 20.0, 24.0],
        [120.0, 22.0, 20.0, 24.0],
        [121.0, 52.0, 20.0, 24.0],
        [60.0, 25.0, 20.0, 24.0],
    ]
    rec = {
        "book_id": "test_book",
        "image_id": "p0",
        "width": 256,
        "height": 256,
        "objects": {"bbox": bboxes_raw},
        "columns": {
            "bbox": [[179.0, 20.0, 22.0, 84.0], [120.0, 22.0, 21.0, 54.0], [60.0, 25.0, 20.0, 24.0]],
            "column_id": ["COL0001", "COL0002", "COL0003"],
            "char_ids": [["C0001", "C0002", "C0003"], ["C0004", "C0005"], ["C0006"]],
            "segment_id": ["SEG0001", "SEG0001", "SEG0002"],
        },
        "segments": {
            "bbox": [[120.0, 20.0, 81.0, 84.0], [60.0, 25.0, 20.0, 24.0]],
            "segment_id": ["SEG0001", "SEG0002"],
            "column_ids": [["COL0001", "COL0002"], ["COL0003"]],
        },
    }
    ann = extract_page_graph_annotation(rec)
    entry = {
        "image_id": "p0",
        "book_id": "test_book",
        "image_tensor": torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8),
        "width": 256,
        "height": 256,
        "bboxes": torch.from_numpy(ann.bboxes),
        "char_next": torch.from_numpy(ann.char_next),
        "char_role": torch.from_numpy(ann.char_role),
        "char_col_id": torch.from_numpy(ann.char_col_id),
        "col_bboxes": torch.from_numpy(ann.col_bboxes),
        "col_start_idx": torch.from_numpy(ann.col_start_idx),
        "col_end_idx": torch.from_numpy(ann.col_end_idx),
        "col_seg_id": torch.from_numpy(ann.col_seg_id),
        "has_exact_cols": True,
        "has_segs": True,
    }
    # Second sample: empty page (tests robustness on 12.4% empty pages in dataset)
    empty_entry = {
        "image_id": "p1_empty",
        "book_id": "test_book",
        "image_tensor": torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8),
        "width": 256,
        "height": 256,
        "bboxes": torch.zeros((0, 4), dtype=torch.float32),
        "char_next": torch.zeros((0,), dtype=torch.long),
        "char_role": torch.zeros((0,), dtype=torch.long),
        "char_col_id": torch.zeros((0,), dtype=torch.long),
        "col_bboxes": torch.zeros((0, 4), dtype=torch.float32),
        "col_start_idx": torch.zeros((0,), dtype=torch.long),
        "col_end_idx": torch.zeros((0,), dtype=torch.long),
        "col_seg_id": torch.zeros((0,), dtype=torch.long),
        "has_exact_cols": False,
        "has_segs": False,
    }
    ds = KuzushijiPageDataset(".", split="val", synthetic_spread_prob=0.0, entries_override=[entry, empty_entry])
    return collate_pages([ds[0], ds[1]], pad_divisor=32, char_bucket_multiple=16, col_bucket_multiple=8)


def test_full_model_forward_backward_and_predict() -> None:
    cfg = ModelConfig(
        backbone_name="resnet18",
        pretrained=False,
        fpn_dim=64,
        knn_k=4,
        char_gnn_layers=2,
        char_gnn_heads=4,
        char_gnn_edge_dim=32,
        col_tf_layers=1,
        col_tf_heads=4,
        det_score_thresh=0.05,
        det_max_objs=20,
    )
    model = KuzushijiDetGNN(cfg)
    criterion = KuzushijiMultiTaskLoss(stride=cfg.det_stride)
    batch = _build_small_batch()

    # Forward + Backward
    model.train()
    outputs = model(batch, run_gnn=True, box_jitter=0.05)
    losses = criterion(outputs, batch, compute_gnn_loss=True)
    assert torch.isfinite(losses["loss"])
    assert losses["loss"].item() > 0.0

    losses["loss"].backward()
    # Confirm gradients flow into backbone, detector, char_gnn, and col_tf
    assert model.det_head.hm_head[-1].weight.grad is not None
    assert model.char_gnn.role_head.weight.grad is not None
    assert model.col_tf.src_proj.weight.grad is not None

    # End-to-End Inference
    preds = model.predict(batch["images"], batch["img_sizes"], score_thresh=0.05, beam_width=4)
    assert len(preds) == 2
    assert "ordered_bboxes" in preds[0] and "columns" in preds[0]


def test_decoders_exact_recovery() -> None:
    # 4 chars forming 2 chains: [0 -> 1] and [2 -> 3]
    k = 2
    knn_idx = torch.tensor([[1, 2], [0, 2], [3, 0], [2, 1]], dtype=torch.long)
    knn_valid = torch.ones((4, 2), dtype=torch.bool)
    next_logits = torch.tensor(
        [
            [5.0, -5.0, -5.0],  # 0 -> 1
            [-5.0, -5.0, 5.0],  # 1 -> END
            [5.0, -5.0, -5.0],  # 2 -> 3
            [-5.0, -5.0, 5.0],  # 3 -> END
        ],
        dtype=torch.float32,
    )
    chains = decode_char_chains(next_logits, knn_idx, knn_valid, n_valid=4)
    assert chains == [[0, 1], [2, 3]]

    # 3 columns with true reading order: [2, 0, 1]
    # rows: [BOS, col0, col1, col2], cols: [col0, col1, col2, EOS]
    col_logits = torch.full((4, 4), -5.0)
    col_logits[0, 2] = 5.0  # BOS -> col2
    col_logits[3, 0] = 5.0  # col2 -> col0
    col_logits[1, 1] = 5.0  # col0 -> col1
    col_logits[2, 3] = 5.0  # col1 -> EOS
    order = decode_column_order_beam(col_logits, m_valid=3, beam_width=4)
    assert order == [2, 0, 1]
