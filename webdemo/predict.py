"""Biến điểm thô của model thành bảng ứng viên có nhãn và trạng thái."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from webdemo.graphindex import GraphIndex
from webdemo.labels import NodeLabels


@dataclass
class Candidate:
    node: int
    entity_id: str
    name: str
    node_type: str
    score: float
    rank: int
    status: str
    baseline_ranks: dict[str, float | None] = field(default_factory=dict)


def rank_candidates(
    scores: np.ndarray,
    index: GraphIndex,
    labels: NodeLabels,
    q: int,
    r: int,
    side: int,
    k: int = 20,
    hide_train: bool = True,
) -> list[Candidate]:
    """`k` node điểm cao nhất, đã bỏ chính `q` và (tuỳ chọn) đáp án đã có trong train.

    Đáp án trong valid/test được giữ lại có chủ ý: đó là lúc người xem thấy model
    đoán trúng một cạnh nó chưa từng được huấn luyện.
    """
    q, r, side, k = int(q), int(r), int(side), int(k)
    if k <= 0:
        return []

    masked = np.asarray(scores, dtype=np.float64).copy()
    masked[q] = -np.inf
    if hide_train:
        tr = np.asarray(index.bundle.train, dtype=np.int64)
        if len(tr):
            if side == 1:
                hit = (tr[:, 0] == q) & (tr[:, 1] == r)
                masked[tr[hit, 2]] = -np.inf
            else:
                hit = (tr[:, 2] == q) & (tr[:, 1] == r)
                masked[tr[hit, 0]] = -np.inf

    keep = int(np.isfinite(masked).sum())
    k = min(k, keep)
    if k <= 0:
        return []

    order = np.argpartition(-masked, k - 1)[:k]
    order = order[np.argsort(-masked[order], kind="stable")]

    out: list[Candidate] = []
    for rank, node in enumerate(order.tolist(), start=1):
        h, t = (q, node) if side == 1 else (node, q)
        out.append(
            Candidate(
                node=node,
                entity_id=index.bundle.entity_ids[node],
                name=labels.display(node),
                node_type=labels.node_type(node),
                score=float(scores[node]),
                rank=rank,
                status=index.status(h, r, t),
            )
        )
    return out


def attach_baseline_ranks(
    cands: list[Candidate], baseline_scores: dict[str, np.ndarray]
) -> None:
    """Gắn thứ hạng của từng node theo từng baseline, tính trên toàn bộ N node.

    Hai điểm quan trọng, vì đây đúng là cột dùng để đối chứng trung thực:

    - Điểm baseline rất thưa nên hầu hết ứng viên nằm trong một khối hoà khổng
      lồ ở mức 0. Lấy hạng tốt nhất trong khối đó khiến baseline trông giỏi hơn
      thực tế hàng chục lần, nên dùng **hạng giữa**.
    - Nếu cả vector bằng 0 thì baseline không có tín hiệu nào (ví dụ node truy
      vấn bậc 0 trong train): trả `None` thay vì hạng, chứ không phải hạng 1 cho
      mọi ứng viên — hiện như thế thành "baseline thắng model ở mọi dòng".
    """
    if not cands or not baseline_scores:
        return
    nodes = np.array([c.node for c in cands], dtype=np.int64)
    for name, scores in baseline_scores.items():
        s = np.asarray(scores, dtype=np.float64)
        if not np.any(s):
            for cand in cands:
                cand.baseline_ranks[name] = None
            continue
        own = s[nodes][:, None]
        greater = (s[None, :] > own).sum(axis=1)
        equal = (s[None, :] == own).sum(axis=1) - 1  # trừ chính nó
        ranks = 1.0 + greater + equal / 2.0
        for cand, rank in zip(cands, ranks.tolist()):
            cand.baseline_ranks[name] = float(rank)
