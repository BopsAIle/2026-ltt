"""Dữ liệu thuần của một knowledge graph, tách hẳn khỏi model.

Lõi nghiệp vụ của web demo (nhãn, chỉ mục đồ thị, đường đi, baseline, xếp hạng)
chỉ nhận `KGBundle`, nên test được bằng đồ thị đồ chơi mà không cần GPU.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class KGBundle:
    name: str
    num_nodes: int
    num_rels: int
    entity_ids: list[str]          # chỉ số -> entity id thô
    relation_names: list[str]      # chỉ số relation -> nhãn
    train: np.ndarray              # [E,3] int64
    valid: np.ndarray
    test: np.ndarray
    train_degree: np.ndarray       # [N]
    raw_names: dict[str, dict] = field(default_factory=dict, repr=False)


def bundle_from_kg(kg, name: str) -> KGBundle:
    """Dựng `KGBundle` từ đối tượng `fuselinker_plus.data.load_kg` trả về."""
    entity_ids = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
    relation_names = [str(kg.kg.index2relation[i][1]) for i in range(kg.num_rels)]

    # PrimeKG chỉ có bản `_rich`, các dataset khác có cả hai.
    raw_names: dict[str, dict] = {}
    for filename in ("fp_names.json", "fp_names_rich.json"):
        names_path = os.path.join(kg.data_dir, filename)
        if os.path.isfile(names_path):
            with open(names_path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                raw_names = loaded
                break

    return KGBundle(
        name=name,
        num_nodes=int(kg.num_nodes),
        num_rels=int(kg.num_rels),
        entity_ids=entity_ids,
        relation_names=relation_names,
        train=np.asarray(kg.train_data, dtype=np.int64),
        valid=np.asarray(kg.valid_data, dtype=np.int64),
        test=np.asarray(kg.test_data, dtype=np.int64),
        train_degree=np.asarray(kg.train_degree, dtype=np.int64),
        raw_names=raw_names,
    )
