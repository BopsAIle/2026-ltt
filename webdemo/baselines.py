"""Baseline tầm thường để đối chứng với model.

Có mặt trong web demo là cố ý: nhiều case study của dự án cho thấy baseline
không học gì đôi khi ngang hoặc thắng model, nên bảng kết quả phải nói ra điều
đó thay vì chỉ khoe cột của model.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from webdemo.graphindex import GraphIndex

PPR_ALPHA = 0.15
PPR_ITERS = 20


def popularity_scores(index: GraphIndex, q: int, r: int, side: int) -> np.ndarray:
    """Số lần mỗi node làm đáp án của relation `r` ở chiều `side` trong train."""
    tr = np.asarray(index.bundle.train, dtype=np.int64)
    out = np.zeros(index.N, dtype=np.float64)
    if not len(tr):
        return out
    rows = tr[tr[:, 1] == int(r)]
    if not len(rows):
        return out
    answers = rows[:, 2] if int(side) == 1 else rows[:, 0]
    np.add.at(out, answers, 1.0)
    return out


def adamic_adar_scores(index: GraphIndex, q: int, r: int, side: int) -> np.ndarray:
    """Tổng `1/log(deg)` trên các lân cận chung với `q`.

    Node bậc 0 hoặc 1 đóng góp 0: `log(1) == 0` nên chia sẽ ra vô cực.
    """
    A = index.adjacency
    deg = index.degree
    w = np.zeros(index.N, dtype=np.float64)
    usable = deg >= 2
    w[usable] = 1.0 / np.log(deg[usable])
    q = int(q)
    neigh = A.indices[A.indptr[q] : A.indptr[q + 1]]
    if not len(neigh):
        return np.zeros(index.N, dtype=np.float64)
    scores = np.asarray(A[neigh].T.dot(w[neigh])).ravel().astype(np.float64)
    scores[q] = 0.0
    return scores


def ppr_scores(index: GraphIndex, q: int, r: int, side: int) -> np.ndarray:
    """Personalized PageRank random-walk từ `q` trên đồ thị train."""
    A = index.adjacency
    deg = index.degree
    q = int(q)
    inv_deg = np.zeros(index.N, dtype=np.float64)
    nz = deg > 0
    inv_deg[nz] = 1.0 / deg[nz]

    x = np.zeros(index.N, dtype=np.float64)
    x[q] = 1.0
    z = x.copy()
    for _ in range(PPR_ITERS):
        z = (1.0 - PPR_ALPHA) * A.T.dot(z * inv_deg) + PPR_ALPHA * x
    z[q] = 0.0
    return z


BASELINES: dict[str, Callable[[GraphIndex, int, int, int], np.ndarray]] = {
    "popularity": popularity_scores,
    "adamic_adar": adamic_adar_scores,
    "ppr": ppr_scores,
}
