from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Character role IDs inside a column
ROLE_COL_START = 0
ROLE_COL_MID = 1
ROLE_COL_END = 2
ROLE_SINGLE_CHAR = 3


@dataclass
class PageGraphAnnotation:
    """Unified character + column + segment reading-order targets for one page."""

    bboxes: np.ndarray  # (N, 4) float32 [x_min, y_min, w, h] in pixels
    char_next: np.ndarray  # (N,) int64 next char index in same column, or -1 if end
    char_role: np.ndarray  # (N,) int64 in {0..3}
    char_col_id: np.ndarray  # (N,) int64 column index in [0, M-1]
    col_bboxes: np.ndarray  # (M, 4) float32 union bbox [x_min, y_min, w, h]
    col_start_idx: np.ndarray  # (M,) int64 first char index of column m
    col_end_idx: np.ndarray  # (M,) int64 last char index of column m
    col_seg_id: np.ndarray  # (M,) int64 segment index or -1 if unavailable
    has_exact_cols: bool
    has_segs: bool


def _union_bbox(boxes: np.ndarray) -> np.ndarray:
    x1 = boxes[:, 0].min()
    y1 = boxes[:, 1].min()
    x2 = (boxes[:, 0] + boxes[:, 2]).max()
    y2 = (boxes[:, 1] + boxes[:, 3]).max()
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


def _build_pseudo_columns(bboxes: np.ndarray) -> list[list[int]]:
    """Segment reading-ordered character sequence into vertical columns.

    EDA on Kotomiya07/kuzushiji-dataset-coco showed 99.81% of consecutive
    `objects` pairs on pages without `columns` follow vertical reading order.
    """
    n = len(bboxes)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    cx = bboxes[:, 0] + bboxes[:, 2] * 0.5
    cy = bboxes[:, 1] + bboxes[:, 3] * 0.5
    med_w = float(np.median(bboxes[:, 2]))
    med_h = float(np.median(bboxes[:, 3]))
    dx_thresh = max(med_w * 1.5, 10.0)
    dy_max_gap = max(med_h * 4.5, 40.0)

    cols: list[list[int]] = [[0]]
    for i in range(1, n):
        dx = abs(cx[i] - cx[i - 1])
        dy = cy[i] - cy[i - 1]
        # Same vertical column: moves downward without excessive horizontal/vertical jump
        if dy > -0.15 * med_h and dy < dy_max_gap and dx < dx_thresh:
            cols[-1].append(i)
        else:
            cols.append([i])
    return cols


def extract_page_graph_annotation(record: dict[str, Any]) -> PageGraphAnnotation:
    """Convert a raw Hugging Face dataset row into unified hierarchical graph targets."""
    objects = record.get("objects") or {}
    raw_bboxes = objects.get("bbox", [])
    n = len(raw_bboxes)

    if n == 0:
        return PageGraphAnnotation(
            bboxes=np.zeros((0, 4), dtype=np.float32),
            char_next=np.zeros((0,), dtype=np.int64),
            char_role=np.zeros((0,), dtype=np.int64),
            char_col_id=np.zeros((0,), dtype=np.int64),
            col_bboxes=np.zeros((0, 4), dtype=np.float32),
            col_start_idx=np.zeros((0,), dtype=np.int64),
            col_end_idx=np.zeros((0,), dtype=np.int64),
            col_seg_id=np.zeros((0,), dtype=np.int64),
            has_exact_cols=False,
            has_segs=False,
        )

    bboxes = np.asarray(raw_bboxes, dtype=np.float32)
    if bboxes.ndim == 1:
        bboxes = np.vstack(raw_bboxes).astype(np.float32)

    cols_raw = record.get("columns") or {}
    raw_col_ids = cols_raw.get("column_id", [])
    raw_char_id_lists = cols_raw.get("char_ids", [])
    raw_col_seg_ids = cols_raw.get("segment_id", [])

    has_exact_cols = len(raw_col_ids) > 0
    col_char_lists: list[list[int]] = []
    col_seg_strs: list[str] = []

    if has_exact_cols:
        used = np.zeros(n, dtype=bool)
        for col_idx, cids in enumerate(raw_char_id_lists):
            idxs: list[int] = []
            for cid in cids:
                if isinstance(cid, str) and cid.startswith("C") and cid[1:].isdigit():
                    idx = int(cid[1:]) - 1
                    if 0 <= idx < n and not used[idx]:
                        idxs.append(idx)
                        used[idx] = True
            if idxs:
                col_char_lists.append(idxs)
                seg_s = raw_col_seg_ids[col_idx] if col_idx < len(raw_col_seg_ids) else ""
                col_seg_strs.append(str(seg_s) if seg_s else "")

        # Fallback if any orphan characters exist outside annotated columns
        orphans = np.where(~used)[0]
        if len(orphans) > 0:
            for o_idx in orphans:
                col_char_lists.append([int(o_idx)])
                col_seg_strs.append("")

        if len(col_char_lists) == 0:
            has_exact_cols = False

    if not has_exact_cols:
        col_char_lists = _build_pseudo_columns(bboxes)
        col_seg_strs = [""] * len(col_char_lists)

    # Re-index characters so column reading order is contiguous [0..N-1]
    # (already 99.9% identical to original `objects` order)
    perm: list[int] = []
    new_col_lists: list[list[int]] = []
    cursor = 0
    for idxs in col_char_lists:
        perm.extend(idxs)
        new_col_lists.append(list(range(cursor, cursor + len(idxs))))
        cursor += len(idxs)

    bboxes = bboxes[perm]
    m = len(new_col_lists)

    char_next = np.full((n,), -1, dtype=np.int64)
    char_role = np.full((n,), ROLE_COL_MID, dtype=np.int64)
    char_col_id = np.zeros((n,), dtype=np.int64)
    col_bboxes = np.zeros((m, 4), dtype=np.float32)
    col_start_idx = np.zeros((m,), dtype=np.int64)
    col_end_idx = np.zeros((m,), dtype=np.int64)

    for col_m, idxs in enumerate(new_col_lists):
        col_start_idx[col_m] = idxs[0]
        col_end_idx[col_m] = idxs[-1]
        col_bboxes[col_m] = _union_bbox(bboxes[idxs])
        for pos, c_idx in enumerate(idxs):
            char_col_id[c_idx] = col_m
            if len(idxs) == 1:
                char_role[c_idx] = ROLE_SINGLE_CHAR
            elif pos == 0:
                char_role[c_idx] = ROLE_COL_START
                char_next[c_idx] = idxs[pos + 1]
            elif pos == len(idxs) - 1:
                char_role[c_idx] = ROLE_COL_END
            else:
                char_role[c_idx] = ROLE_COL_MID
                char_next[c_idx] = idxs[pos + 1]

    # Map segment IDs if present
    seg_vocab: dict[str, int] = {}
    col_seg_id = np.full((m,), -1, dtype=np.int64)
    for col_m, s in enumerate(col_seg_strs):
        if s:
            if s not in seg_vocab:
                seg_vocab[s] = len(seg_vocab)
            col_seg_id[col_m] = seg_vocab[s]
    has_segs = len(seg_vocab) > 0

    return PageGraphAnnotation(
        bboxes=bboxes,
        char_next=char_next,
        char_role=char_role,
        char_col_id=char_col_id,
        col_bboxes=col_bboxes,
        col_start_idx=col_start_idx,
        col_end_idx=col_end_idx,
        col_seg_id=col_seg_id,
        has_exact_cols=has_exact_cols,
        has_segs=has_segs,
    )
