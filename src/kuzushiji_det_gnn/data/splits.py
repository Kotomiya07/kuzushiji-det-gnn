from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BookStats:
    book_id: str
    num_pages: int
    has_columns: bool
    has_multi_segments: bool


def assign_book_splits(
    records: Iterable[dict],
    val_books: int = 5,
    test_books: int = 5,
    seed: int = 42,
) -> dict[str, str]:
    """Stratified book-level split to prevent page-to-page data leakage.

    Balances three strata across train/val/test:
      - stratum 2: books with multi-segment pages (>=2 segments on >=1 page)
      - stratum 1: books with column annotations (single-segment only)
      - stratum 0: books without column annotations
    """
    page_counts: dict[str, int] = defaultdict(int)
    book_has_cols: dict[str, bool] = defaultdict(bool)
    book_multi_seg: dict[str, bool] = defaultdict(bool)

    for rec in records:
        bid = str(rec["book_id"])
        page_counts[bid] += 1
        cols = rec.get("columns") or {}
        segs = rec.get("segments") or {}
        if len(cols.get("column_id", [])) > 0:
            book_has_cols[bid] = True
        if len(segs.get("segment_id", [])) >= 2:
            book_multi_seg[bid] = True

    strata: dict[int, list[BookStats]] = {0: [], 1: [], 2: []}
    for bid, cnt in sorted(page_counts.items()):
        s = 2 if book_multi_seg[bid] else (1 if book_has_cols[bid] else 0)
        strata[s].append(
            BookStats(
                book_id=bid,
                num_pages=cnt,
                has_columns=book_has_cols[bid],
                has_multi_segments=book_multi_seg[bid],
            )
        )

    rng = np.random.default_rng(seed)
    ordered_books: list[BookStats] = []
    # Interleave strata after deterministic shuffle so val/test receive balanced strata
    shuffled = {}
    for s in (2, 1, 0):
        arr = list(strata[s])
        rng.shuffle(arr)
        shuffled[s] = arr

    max_len = max((len(v) for v in shuffled.values()), default=0)
    for i in range(max_len):
        for s in (2, 1, 0):
            if i < len(shuffled[s]):
                ordered_books.append(shuffled[s][i])

    split_map: dict[str, str] = {}
    total_books = len(ordered_books)
    n_test = min(test_books, max(0, total_books - 2))
    n_val = min(val_books, max(0, total_books - n_test - 1))

    for idx, b in enumerate(ordered_books):
        if idx < n_test:
            split_map[b.book_id] = "test"
        elif idx < n_test + n_val:
            split_map[b.book_id] = "val"
        else:
            split_map[b.book_id] = "train"

    return split_map
