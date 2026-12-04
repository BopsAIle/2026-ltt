"""Shared helpers for case study #4 (Hetionet gene -> compound expression modulation).

Index space = FuseLinker2026/fuselinker/hetionet_aligned/entity2index.pkl, i.e. exactly the space of
research_notes/.../data_niche/scores_hetionet_aligned.npz and emb_hetionet_s*.pt.
Rank convention: filtered against train+valid+test, rank = 1 + #greater + 0.5*#equal.
"""
from __future__ import annotations

import gzip
import json
import os
import sys

import numpy as np

ROOT = "/home/anhlq/Documents/2026-ltt"
DATA_DIR = f"{ROOT}/FuseLinker2026/fuselinker/hetionet_aligned"
CS_DIR = f"{ROOT}/case-study/hetionet_cs4"
OUT_DIR = f"{CS_DIR}/out"
CTD_DIR = f"{CS_DIR}/external/ctd"
NICHE_DIR = f"{ROOT}/research_notes/Case study thiết thực cho FuseLinker/data_niche"
SEEDS = (42, 43, 44)
RELS = ("CdG", "CuG")  # CdG = compound DOWN-regulates gene (main question), CuG = up
os.makedirs(OUT_DIR, exist_ok=True)


class HetKG:
    """Graph + index maps, loaded through fuselinker_plus.data so the order is guaranteed identical."""

    def __init__(self):
        sys.path.insert(0, ROOT)
        os.environ.setdefault("DGLBACKEND", "pytorch")
        from fuselinker_plus import data as fdata

        kg = fdata.load_kg("hetionet_aligned")
        self.kg = kg
        self.N = kg.num_nodes
        self.R = kg.num_rels
        self.rel_names = [kg.kg.index2relation[i][1] for i in range(self.R)]
        self.ents = [str(kg.kg.index2entity[i]) for i in range(self.N)]
        self.e2i = {e: i for i, e in enumerate(self.ents)}
        self.train = np.asarray(kg.train_data, np.int64)
        self.valid = np.asarray(kg.valid_data, np.int64)
        self.test = np.asarray(kg.test_data, np.int64)
        self.total = np.asarray(kg.total_data, np.int64)
        self.train_degree = np.asarray(kg.train_degree)
        names = json.load(open(f"{DATA_DIR}/fp_names_rich.json"))
        self.names = names
        self.types = np.array([names[e]["type"] if e in names else "?" for e in self.ents])
        self.name_of = {i: names.get(e, {}).get("name", e) for i, e in enumerate(self.ents)}

    def rid(self, rel: str) -> int:
        return self.rel_names.index(rel)

    def compound_idx(self) -> np.ndarray:
        return np.where(self.types == "Compound")[0]

    def gene_idx(self) -> np.ndarray:
        return np.where(self.types == "Gene")[0]

    def drugbank_id(self, i: int) -> str:
        e = self.ents[i]
        return e.split("::", 1)[1] if e.startswith("Compound::") else ""

    def entrez(self, i: int) -> str:
        e = self.ents[i]
        return e.split("::", 1)[1] if e.startswith("Gene::") else ""


_kg = None


def get_kg() -> HetKG:
    global _kg
    if _kg is None:
        _kg = HetKG()
    return _kg


def known_pairs(kg: HetKG, rel: str):
    """{(gene, rel) -> set(compounds)} over train+valid+test (for filtering)."""
    r = kg.rid(rel)
    out = {}
    for h, rr, t in kg.total[kg.total[:, 1] == r].tolist():
        out.setdefault(t, set()).add(h)
    return out


def bootstrap_gene(values_by_gene, n_boot=2000, seed=0, stat=np.mean):
    """values_by_gene: 1-D array, one value per gene. Returns (mean, lo, hi)."""
    v = np.asarray(values_by_gene, float)
    rng = np.random.default_rng(seed)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_bootstrap(a_by_gene, b_by_gene, n_boot=2000, seed=0):
    """Delta = mean(a) - mean(b), resampling genes jointly."""
    a, b = np.asarray(a_by_gene, float), np.asarray(b_by_gene, float)
    rng = np.random.default_rng(seed)
    d = a - b
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load_scored(rel: str, tag: str = ""):
    """The per-gene metric file for `rel`, with the KLaR pass merged in.

    KLaR was scored in its own pass (s5) and may hold the genes in a different order, so every KLaR
    column is re-indexed onto the FL++ gene order before merging; a KLaR file that does not cover
    every FL++ gene is skipped loudly rather than merged half-way.
    Returns (dict of arrays, model names in table order).
    """
    import numpy as _np

    Z0 = _np.load(f"{OUT_DIR}/scored{tag}_{rel}.npz", allow_pickle=True)
    Z = {k: Z0[k] for k in Z0.files}
    models = [str(m) for m in Z["models"]]
    ref0 = f"flpp_s{SEEDS[0]}"
    try:
        K = _np.load(f"{OUT_DIR}/scored_klar{tag}_{rel}.npz", allow_pickle=True)
    except FileNotFoundError:
        print(f"  ! no KLaR file for {rel}{tag}")
        return Z, models
    for key in ("A", "B"):
        for m in [str(x) for x in K["models"]]:
            if f"{key}__{m}__gene" not in K.files:
                continue
            ref = Z[f"{key}__{ref0}__gene"]
            kg_ = K[f"{key}__{m}__gene"]
            if not _np.array_equal(ref, kg_):
                pos = {g: i for i, g in enumerate(kg_.tolist())}
                if not set(ref.tolist()) <= set(pos):
                    print(f"  ! KLaR {key}/{m} covers only {len(pos)}/{len(ref)} genes - skipped")
                    continue
                sel = _np.array([pos[g] for g in ref.tolist()])
            else:
                sel = _np.arange(len(ref))
            for f in K.files:
                if f.startswith(f"{key}__{m}__"):
                    Z[f] = K[f][sel]
            if m not in models:
                models.append(m)
    return Z, models


def open_ctd(fname: str):
    return gzip.open(f"{CTD_DIR}/{fname}", "rt", encoding="utf-8", errors="replace")
