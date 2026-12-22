"""Exact Filtered Ranking Evaluator for FuseLinker++ v2 (FL++ v2).

Bit-for-bit compatible with:
  1. `baselines_kge.run_kge.full_ranks` & `fuselinker_plus.evaluate.full_ranks` (full untyped filtered ranking).
  2. `case-study/caseB/scripts/mine.py:slot_ranks` (slot-constrained `typed=2` filtered ranking for PPR/AA/nncopy comparison).

Query ordering everywhere:
  - First `E` queries (`side = 0`): head prediction `(?, r, t)` -> reciprocal `(t, r + R, ?h)`.
  - Next  `E` queries (`side = 1`): tail prediction `(h, r, ?)` -> reciprocal `(h, r, ?t)`.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from fuselinker_plus.evaluate import SLICES, metrics_for, rank_metrics, slice_masks


class FilterIndex:
    """CSR-packed filter index of known `total_data` entities excluding the true answer."""

    def __init__(self, triples: np.ndarray, total_data: np.ndarray):
        tails, heads = defaultdict(list), defaultdict(list)
        for h, r, t in np.asarray(total_data, dtype=np.int64).tolist():
            tails[(h, r)].append(t)
            heads[(r, t)].append(h)
        tails = {k: np.unique(v) for k, v in tails.items()}
        heads = {k: np.unique(v) for k, v in heads.items()}

        triples = np.asarray(triples, dtype=np.int64)
        E = len(triples)
        cols, offs = [], [0]
        for side in (0, 1):
            for h, r, t in triples.tolist():
                known = heads[(r, t)] if side == 0 else tails[(h, r)]
                ans = h if side == 0 else t
                k = known[known != ans]
                cols.append(k)
                offs.append(offs[-1] + len(k))
        self.cols = (
            torch.from_numpy(np.concatenate(cols).astype(np.int64))
            if cols
            else torch.empty(0, dtype=torch.long)
        )
        self.offs = np.asarray(offs, dtype=np.int64)
        self.E = E

    def rows_cols(self, q0: int, q1: int) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.offs[q0], self.offs[q1]
        cols = self.cols[a:b]
        counts = np.diff(self.offs[q0 : q1 + 1])
        rows = torch.from_numpy(np.repeat(np.arange(q1 - q0), counts))
        return rows, cols


@torch.no_grad()
def full_ranks(
    model,
    triples: np.ndarray,
    fidx: FilterIndex,
    num_rels: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """1-indexed full filtered ranks `[2E]` over all `N` nodes (half-ties)."""
    was_training = model.training
    model.eval()
    ctx = model.prepare()
    triples_t = torch.as_tensor(np.asarray(triples, dtype=np.int64), dtype=torch.long, device=device)
    E = len(triples_t)
    out = np.empty(2 * E, dtype=np.float64)

    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = triples_t[s : s + batch_size]
            if side == 0:
                q_e, q_r, ans = b[:, 2], b[:, 1] + num_rels, b[:, 0]
            else:
                q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
            scores = model.score_all(q_e, q_r, ctx).float()
            target = scores.gather(1, ans.view(-1, 1)).clone()
            q0 = side * E + s
            rows, cols = fidx.rows_cols(q0, q0 + len(b))
            if len(rows):
                scores[rows.to(device), cols.to(device)] = float("-inf")
            greater = (scores > target).sum(1).double()
            equal = (scores == target).sum(1).double() - 1.0
            out[q0 : q0 + len(b)] = (1.0 + greater + 0.5 * equal).cpu().numpy()

    if was_training:
        model.train()
    return out


@torch.no_grad()
def slot_ranks(
    model,
    triples: np.ndarray,
    train_data: np.ndarray,
    fidx: FilterIndex,
    num_nodes: int,
    num_rels: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Slot-constrained (`typed=2`) filtered ranks `[2E]`, matching `case-study/caseB/scripts/mine.py`."""
    was_training = model.training
    model.eval()
    ctx = model.prepare()

    tr = np.asarray(train_data, dtype=np.int64)
    cnt = np.zeros((2 * num_rels, num_nodes), dtype=np.int64)
    np.add.at(cnt, (tr[:, 1] + num_rels, tr[:, 0]), 1)  # side 0: head slot (q_r = r + R)
    np.add.at(cnt, (tr[:, 1], tr[:, 2]), 1)             # side 1: tail slot (q_r = r)
    slot_valid = torch.from_numpy(cnt > 0).to(device)

    triples_t = torch.as_tensor(np.asarray(triples, dtype=np.int64), dtype=torch.long, device=device)
    E = len(triples_t)
    out = np.empty(2 * E, dtype=np.float64)

    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = triples_t[s : s + batch_size]
            if side == 0:
                q_e, q_r, ans = b[:, 2], b[:, 1] + num_rels, b[:, 0]
            else:
                q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
            scores = model.score_all(q_e, q_r, ctx).double()
            ar = torch.arange(len(b), device=device)
            target = scores[ar, ans].clone()

            valid_cands = slot_valid[q_r]  # [B, N]
            scores = scores.masked_fill(~valid_cands, float("-inf"))
            q0 = side * E + s
            rows, cols = fidx.rows_cols(q0, q0 + len(b))
            if len(rows):
                scores[rows.to(device), cols.to(device)] = float("-inf")
            scores[ar, ans] = target
            greater = (scores > target.unsqueeze(1)).sum(1).double()
            equal = (scores == target.unsqueeze(1)).sum(1).double() - 1.0
            out[q0 : q0 + len(b)] = (1.0 + greater + 0.5 * equal).cpu().numpy()

    if was_training:
        model.train()
    return out


def detailed_slice_report(ranks: np.ndarray, triples: np.ndarray, train_degree: np.ndarray) -> dict:
    """Compute standard c1..c4 rows (with degree buckets) PLUS directional c2 (`c2q`, `c2a`)."""
    triples = np.asarray(triples, dtype=np.int64)
    train_degree = np.asarray(train_degree, dtype=np.int64)
    seen = train_degree > 0
    masks = slice_masks(triples, seen)
    answer_deg = np.concatenate([train_degree[triples[:, 0]], train_degree[triples[:, 2]]])

    rows = []
    for name in SLICES:
        m = masks[name]
        qm = np.concatenate([m, m])
        row = {"slice": name, "n_edges": int(m.sum()), "n_queries": int(qm.sum())}
        row.update(metrics_for(ranks, qm, answer_deg))
        rows.append(row)

    # Directional c2 breakdown matching `baselines_kge/slices_report.py`:
    # side 0 predicts head (query=t, answer=h); side 1 predicts tail (query=h, answer=t)
    qn = np.concatenate([triples[:, 2], triples[:, 0]])
    an = np.concatenate([triples[:, 0], triples[:, 2]])
    c2q_mask = (~seen[qn]) & seen[an]
    c2a_mask = seen[qn] & (~seen[an])
    directional = {
        "c2_query_unseen": {"n_queries": int(c2q_mask.sum()), **rank_metrics(ranks[c2q_mask])},
        "c2_answer_unseen": {"n_queries": int(c2a_mask.sum()), **rank_metrics(ranks[c2a_mask])},
    }
    return {"rows": rows, "directional_c2": directional}
