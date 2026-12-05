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
    """Decode Stage-2 next-character logits into cycle-free 1-to-1 column chains."""
    if n_valid == 0:
        return []
    if n_valid == 1:
        return [[0]]

    probs = F.softmax(next_logits[:n_valid].float(), dim=-1).cpu().numpy()
    nbrs = knn_idx[:n_valid].cpu().numpy()
    valid = knn_valid[:n_valid].cpu().numpy()
    k = nbrs.shape[1]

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

    for _, u, v in candidates:
        if next_of[u] != -1 or prev_of[v] != -1:
            continue
        hu = u
        while prev_of[hu] != -1:
            hu = int(prev_of[hu])
        if hu == v:
            continue
        next_of[u] = v
        prev_of[v] = u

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
def decode_order_pairwise(a_logits: torch.Tensor | np.ndarray, m_valid: int, sweeps: int = 4) -> list[int]:
    """Fast O(M^2) row-sum + insertion local search decoder (from sumi-ocr OrderNet).

    a_logits[i, j] > 0 means column i precedes column j in reading order.
    """
    if m_valid <= 1:
        return list(range(m_valid))
    a = a_logits[:m_valid, :m_valid].float().cpu().numpy() if isinstance(a_logits, torch.Tensor) else a_logits[:m_valid, :m_valid]
    lp = -np.logaddexp(0.0, -a)
    order = np.argsort(-lp.sum(1) + lp.sum(0))
    for _ in range(sweeps):
        improved = False
        for x in order.copy():
            rest = order[order != x]
            before = lp[rest, x]
            after = lp[x, rest]
            gains = np.concatenate(([0.0], np.cumsum(before))) + np.concatenate(
                (np.cumsum(after[::-1])[::-1], [0.0])
            )
            k = int(np.argmax(gains))
            cur = int(np.nonzero(order == x)[0][0])
            if gains[k] > gains[cur] + 1e-6:
                order = np.insert(rest, k, x)
                improved = True
        if not improved:
            break
    return [int(v) for v in order]


@torch.no_grad()
def decode_column_order_beam(
    col_trans_logits: torch.Tensor,
    m_valid: int,
    beam_width: int = 8,
    col_order_a: torch.Tensor | None = None,
    pair_weight: float = 0.25,
) -> list[int]:
    """Beam-search Hamiltonian path decoder optionally fused with global pairwise order logits."""
    if m_valid == 0:
        return []
    if m_valid == 1:
        return [0]

    m_pad = col_trans_logits.shape[0] - 1
    row_idx = list(range(0, m_valid + 1))
    col_idx = list(range(0, m_valid)) + [m_pad]
    sub = col_trans_logits[row_idx][:, col_idx].float()
    log_probs = F.log_softmax(sub, dim=-1).cpu().numpy()

    pair_lp = None
    if col_order_a is not None and pair_weight > 0.0:
        a_np = col_order_a[:m_valid, :m_valid].float().cpu().numpy()
        pair_lp = -np.logaddexp(0.0, -a_np)  # log P(i before j)

    beams: list[tuple[float, int, int, tuple[int, ...]]] = [(0.0, 0, 0, ())]

    for _ in range(m_valid):
        next_beams: list[tuple[float, int, int, tuple[int, ...]]] = []
        for score, last_row, mask, path in beams:
            row_lp = log_probs[last_row, :m_valid]
            unvisited = [c for c in range(m_valid) if not (mask & (1 << c))]
            scored_cands: list[tuple[float, int]] = []
            for c in unvisited:
                step_s = float(row_lp[c])
                if pair_lp is not None and path:
                    # Reward placing c after all already-visited columns in `path`
                    step_s += pair_weight * float(pair_lp[list(path), c].mean())
                scored_cands.append((step_s, c))
            scored_cands.sort(key=lambda x: x[0], reverse=True)
            for step_s, c in scored_cands[:beam_width]:
                next_beams.append((score + step_s, c + 1, mask | (1 << c), path + (c,)))
        next_beams.sort(key=lambda x: x[0], reverse=True)
        beams = next_beams[:beam_width]

    best_score = -math.inf
    best_path: tuple[int, ...] = tuple(range(m_valid))
    for score, last_row, _, path in beams:
        total = score + float(log_probs[last_row, m_valid])
        if total > best_score:
            best_score = total
            best_path = path

    return list(best_path)
