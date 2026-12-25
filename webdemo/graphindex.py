"""Chỉ mục đồ thị: cạnh thuộc split nào, đáp án đã biết, lân cận, adjacency.

`adjacency` và `degree` tính lười rồi nhớ lại, vì PrimeKG có 3,2 triệu cạnh và
không phải truy vấn nào cũng cần tới chúng.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import scipy.sparse as sp

from webdemo.bundle import KGBundle

SPLITS = ("train", "valid", "test")


class GraphIndex:
    def __init__(self, bundle: KGBundle):
        self.bundle = bundle
        self.N = bundle.num_nodes

        self._split_of: dict[tuple[int, int, int], str] = {}
        self._by_node: dict[int, list[dict]] = defaultdict(list)
        tails: dict[tuple[int, int], set[int]] = defaultdict(set)
        heads: dict[tuple[int, int], set[int]] = defaultdict(set)

        for split in SPLITS:
            triples = getattr(bundle, split)
            for h, r, t in np.asarray(triples, dtype=np.int64).tolist():
                key = (h, r, t)
                if key not in self._split_of:
                    self._split_of[key] = split
                edge = {"h": h, "r": r, "t": t, "split": self._split_of[key]}
                self._by_node[h].append(edge)
                if t != h:
                    self._by_node[t].append(edge)
                tails[(h, r)].add(t)
                heads[(r, t)].add(h)

        self._tails = {k: np.array(sorted(v), dtype=np.int64) for k, v in tails.items()}
        self._heads = {k: np.array(sorted(v), dtype=np.int64) for k, v in heads.items()}
        self._adjacency: sp.csr_matrix | None = None
        self._degree: np.ndarray | None = None

    def status(self, h: int, r: int, t: int) -> str:
        return self._split_of.get((int(h), int(r), int(t)), "new")

    def known_answers(self, q: int, r: int, side: int) -> np.ndarray:
        """Đáp án đã biết ở mọi split. side=1 hỏi tail `(q,r,?)`, side=0 hỏi head `(?,r,q)`."""
        table = self._tails if int(side) == 1 else self._heads
        key = (int(q), int(r)) if int(side) == 1 else (int(r), int(q))
        return table.get(key, np.zeros(0, dtype=np.int64))

    def neighbors(self, node: int, limit: int = 50) -> list[dict]:
        """Cạnh của `node` ở cả hai chiều, train trước rồi valid rồi test."""
        edges = self._by_node.get(int(node), [])
        ordered = sorted(edges, key=lambda e: SPLITS.index(e["split"]))
        return [dict(e) for e in ordered[: max(0, int(limit))]]

    @property
    def adjacency(self) -> sp.csr_matrix:
        if self._adjacency is None:
            tr = np.asarray(self.bundle.train, dtype=np.int64)
            rows = np.concatenate([tr[:, 0], tr[:, 2]]) if len(tr) else np.zeros(0, dtype=np.int64)
            cols = np.concatenate([tr[:, 2], tr[:, 0]]) if len(tr) else np.zeros(0, dtype=np.int64)
            data = np.ones(len(rows), dtype=np.float32)
            A = sp.coo_matrix((data, (rows, cols)), shape=(self.N, self.N)).tocsr()
            A.data[:] = 1.0
            A.setdiag(0)
            A.eliminate_zeros()
            self._adjacency = A
        return self._adjacency

    @property
    def degree(self) -> np.ndarray:
        if self._degree is None:
            self._degree = np.asarray(self.adjacency.sum(axis=1)).ravel()
        return self._degree
