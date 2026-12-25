"""Đồ thị đồ chơi dùng chung cho test của webdemo (không cần GPU)."""
from __future__ import annotations

import numpy as np

from webdemo.bundle import KGBundle


def bundle4() -> KGBundle:
    """4 node, 1 relation. train 0->1, valid 1->2, test 0->2; node 3 cô lập."""
    return KGBundle(
        name="toy",
        num_nodes=4,
        num_rels=1,
        entity_ids=["D001", "HSA:5139", "X999", "ISO1"],
        relation_names=["DRUG_TARGET_GENE"],
        train=np.array([[0, 0, 1]], dtype=np.int64),
        valid=np.array([[1, 0, 2]], dtype=np.int64),
        test=np.array([[0, 0, 2]], dtype=np.int64),
        train_degree=np.array([1, 1, 0, 0], dtype=np.int64),
        raw_names={
            "D001": {"name": "Aspirin", "type": "Drug"},
            "HSA:5139": {"name": "PDE3A (phosphodiesterase 3A)", "type": "Gene"},
        },
    )


def chain() -> KGBundle:
    """Chuỗi 0-1-2-3 trong train (relation 0), node 4 cô lập."""
    return KGBundle(
        name="chain",
        num_nodes=5,
        num_rels=1,
        entity_ids=[f"N{i}" for i in range(5)],
        relation_names=["LINK"],
        train=np.array([[0, 0, 1], [1, 0, 2], [2, 0, 3]], dtype=np.int64),
        valid=np.zeros((0, 3), dtype=np.int64),
        test=np.zeros((0, 3), dtype=np.int64),
        train_degree=np.array([1, 2, 2, 1, 0], dtype=np.int64),
        raw_names={},
    )


def star() -> KGBundle:
    """0-1, 0-2; 1-3; 2-4..2-8. Node 3 chung lân cận bậc thấp (1) với 0,
    node 8 chung lân cận bậc cao (2) — để kiểm tra Adamic-Adar."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8)]
    train = np.array([[h, 0, t] for h, t in edges], dtype=np.int64)
    deg = np.zeros(9, dtype=np.int64)
    for h, t in edges:
        deg[h] += 1
        deg[t] += 1
    return KGBundle(
        name="star",
        num_nodes=9,
        num_rels=2,
        entity_ids=[f"S{i}" for i in range(9)],
        relation_names=["LINK", "OTHER"],
        train=train,
        valid=np.zeros((0, 3), dtype=np.int64),
        test=np.zeros((0, 3), dtype=np.int64),
        train_degree=deg,
        raw_names={},
    )


def popularity_bundle() -> KGBundle:
    """Relation 0: node 2 là đáp án 2 lần, node 1 một lần. Relation 1 không xuất hiện."""
    return KGBundle(
        name="pop",
        num_nodes=5,
        num_rels=2,
        entity_ids=[f"P{i}" for i in range(5)],
        relation_names=["R0", "R1"],
        train=np.array([[0, 0, 2], [3, 0, 2], [0, 0, 1]], dtype=np.int64),
        valid=np.zeros((0, 3), dtype=np.int64),
        test=np.zeros((0, 3), dtype=np.int64),
        train_degree=np.array([2, 1, 2, 1, 0], dtype=np.int64),
        raw_names={},
    )
