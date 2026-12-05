from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def decode_char_chains(
    next_logits: torch.Tensor,
    knn_idx: torch.Tensor,
    knn_valid: torch.Tensor,
    n_valid: int,
    min_link_prob: float = 0.25,
) -> list[list[int]]:
    """Decode Stage-2 next-character logits into cycle-free 1-to-1 column chains.

    Args:
        next_logits: (N, K+1) logits for one page (last index K = END_OF_COL)
        knn_idx: (N, K) neighbor indices
        knn_valid: (N, K) bool
        n_valid: number of valid characters on this page
        min_link_prob: minimum softmax probability to accept a char->char link

    Returns:
        List of columns, each an ordered list of character indices in [0, n_valid-1].
    """
    if n_valid == 0:
        return []
    if n_valid == 1:
        return [[0]]

    probs = F.softmax(next_logits[:n_valid].float(), dim=-1).cpu().numpy()  # (N, K+1)
    nbrs = knn_idx[:n_valid].cpu().numpy()
    valid = knn_valid[:n_valid].cpu().numpy()
    k = nbrs.shape[1]

    # Collect candidate directed edges sorted by descending probability
    candidates: list[tuple[float, int, int]] = []
    for u in range(n_valid):
        eoc_p = float(probs[u, k])
        for j in range(k):
            if not valid[u, j]:
                continue
            v = int(nbrs[u, j])
            if v >= n_valid or v == u:
                continue
            p = float(probs[u, j])
            if p >= min_link_prob and p > eoc_p:
                candidates.append((p, u, v))

    candidates.sort(key=lambda x: x[0], reverse=True)

    next_of = np.full(n_valid, -1, dtype=np.int64)
    prev_of = np.full(n_valid, -1, dtype=np.int64)
    # Union-find / head-tail tracking to prevent cycles in O(1)
    head_of = np.arange(n_valid, dtype=np.int64)
    tail_of = np.arange(n_valid, dtype=np.int64)

    for _, u, v in candidates:
        if next_of[u] != -1 or prev_of[v] != -1:
            continue
        # Cycle check: if u and v already share the same chain head, linking u->v closes a cycle
        hu = u
        while prev_of[hu] != -1:
            hu = int(prev_of[hu])
        if hu == v:
            continue
        next_of[u] = v
        prev_of[v] = u
        head_of[v] = hu
        tail_of[hu] = tail_of[v]

    # Reconstruct chains starting from all nodes with in-degree 0
    chains: list[list[int]] = []
    visited = np.zeros(n_valid, dtype=bool)
    for u in range(n_valid):
        if prev_of[u] == -1 and not visited[u]:
            chain: list[int] = []
            cur = u
            while cur != -1 and not visited[cur]:
                visited[cur] = True
                chain.append(int(cur))
                cur = int(next_of[cur])
            chains.append(chain)

    return chains


@torch.no_grad()
def decode_column_order_beam(
    col_trans_logits: torch.Tensor,
    m_valid: int,
    beam_width: int = 8,
) -> list[int]:
    """Decode Stage-3 column transition logits into a cycle-free reading order [0..M-1].

    Args:
        col_trans_logits: (M+1, M+1) logits where rows=[BOS, col_0..M-1], cols=[col_0..M-1, EOS]
        m_valid: number of valid columns on this page
        beam_width: beam size for Hamiltonian path decoding

    Returns:
        Ordered list of column indices of length `m_valid`.
    """
    if m_valid == 0:
        return []
    if m_valid == 1:
        return [0]

    # Slice valid submatrix: rows [0 (BOS), 1..m_valid], cols [0..m_valid-1, EOS]
    m_pad = col_trans_logits.shape[0] - 1
    row_idx = list(range(0, m_valid + 1))
    col_idx = list(range(0, m_valid)) + [m_pad]
    sub = col_trans_logits[row_idx][:, col_idx].float()
    log_probs = F.log_softmax(sub, dim=-1).cpu().numpy()  # (M+1, M+1)

    # Beam state: (cumulative_log_prob, last_row_idx, visited_bitmask, path_tuple)
    # Row 0 is BOS; column c corresponds to row (c + 1) and target column c; EOS is target m_valid.
    beams: list[tuple[float, int, int, tuple[int, ...]]] = [(0.0, 0, 0, ())]

    for _ in range(m_valid):
        next_beams: list[tuple[float, int, int, tuple[int, ...]]] = []
        for score, last_row, mask, path in beams:
            row_lp = log_probs[last_row, :m_valid]
            # Sort unvisited columns by descending transition log-prob; keep top beam_width
            unvisited = [c for c in range(m_valid) if not (mask & (1 << c))]
            unvisited.sort(key=lambda c: float(row_lp[c]), reverse=True)
            for c in unvisited[:beam_width]:
                next_beams.append((score + float(row_lp[c]), c + 1, mask | (1 << c), path + (c,)))
        next_beams.sort(key=lambda x: x[0], reverse=True)
        beams = next_beams[:beam_width]

    # Add EOS transition score from the final column
    best_score = -math.inf
    best_path: tuple[int, ...] = tuple(range(m_valid))
    for score, last_row, _, path in beams:
        total = score + float(log_probs[last_row, m_valid])
        if total > best_score:
            best_score = total
            best_path = path

    return list(best_path)
