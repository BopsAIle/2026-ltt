"""Đường đi ngắn nhất trong đồ thị train, để giải thích một dự đoán.

BFS hai chiều: tail được đề xuất thường nằm xa hoặc không nối được, nên phải
dừng sớm thay vì duyệt hết đồ thị.
"""
from __future__ import annotations

import math

from webdemo.graphindex import GraphIndex


def _expand(index: GraphIndex, frontier: set[int], seen: dict[int, int | None]) -> set[int]:
    """Một lớp BFS; ghi cha vào `seen` cho các node mới."""
    A = index.adjacency
    nxt: set[int] = set()
    for u in frontier:
        for v in A.indices[A.indptr[u] : A.indptr[u + 1]].tolist():
            if v not in seen:
                seen[v] = u
                nxt.add(v)
    return nxt


def _walk_to_root(node: int, parents: dict[int, int | None]) -> list[int]:
    out = [node]
    while parents[out[-1]] is not None:
        out.append(parents[out[-1]])
    return out


def shortest_path(index: GraphIndex, src: int, dst: int, max_hops: int = 3) -> list[dict] | None:
    """Danh sách cạnh `{"h","r","t"}` nối `src` tới `dst`, hoặc `None` nếu không có.

    Cạnh giữ đúng chiều như trong train; `r` là relation của cạnh đó.
    """
    src, dst, max_hops = int(src), int(dst), int(max_hops)
    if src == dst:
        return []
    if max_hops <= 0:
        return None

    hops_from_src = math.ceil(max_hops / 2)
    hops_from_dst = max_hops - hops_from_src

    par_s: dict[int, int | None] = {src: None}
    par_d: dict[int, int | None] = {dst: None}
    front_s, front_d = {src}, {dst}
    meet: int | None = None

    for step in range(max(hops_from_src, hops_from_dst)):
        if step < hops_from_src and front_s:
            front_s = _expand(index, front_s, par_s)
            common = front_s & par_d.keys()
            if common:
                meet = min(common)
                break
        if step < hops_from_dst and front_d:
            front_d = _expand(index, front_d, par_d)
            common = front_d & par_s.keys()
            if common:
                meet = min(common)
                break

    if meet is None:
        return None

    nodes = _walk_to_root(meet, par_s)[::-1] + _walk_to_root(meet, par_d)[1:]
    if len(nodes) - 1 > max_hops:
        return None

    edges: list[dict] = []
    for u, v in zip(nodes, nodes[1:]):
        r = index.train_relation(u, v)
        if r is None:
            return None
        # Giữ đúng chiều cạnh gốc trong train.
        if index.status(u, r, v) == "train":
            edges.append({"h": u, "r": r, "t": v})
        else:
            edges.append({"h": v, "r": r, "t": u})
    return edges
