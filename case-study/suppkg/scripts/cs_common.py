"""Shared helpers for SuppKG case study #2: data, names, provenance, filtered rank, top-k.

Index space = FuseLinker2026/fuselinker/suppkg_v1/entity2index.pkl (identical for FL++, KLaR, popularity).
Rank convention (same as fuselinker_plus/evaluate.full_ranks and KLaR):
  filtered against train+valid+test, rank = 1 + #greater + 0.5 * #equal (1-indexed).
Full-rank array order everywhere in this folder: first all head queries (?, r, t), then all tail
queries (h, r, ?) -- the order of fuselinker_plus.evaluate.full_ranks.
"""
from __future__ import annotations

import csv
import json
import os
import pickle
from collections import defaultdict
from functools import lru_cache

import numpy as np

ROOT = "/home/anhlq/Documents/2026-ltt"
DATA_DIR = f"{ROOT}/FuseLinker2026/fuselinker/suppkg_v1"
CS_DIR = f"{ROOT}/case-study/suppkg"
OUT_DIR = f"{CS_DIR}/out"
ANN_DIR = f"{CS_DIR}/annotations"
SYMMETRIC_RELS = ("INTERACTS_WITH", "COEXISTS_WITH")
SEEDS = (42, 43, 44)
MODELS = ("flplus", "klar", "pop")
MODEL_LABEL = {"flplus": "FL++", "klar": "KLaR", "pop": "Popularity"}

os.makedirs(OUT_DIR, exist_ok=True)


class SuppKG:
    def __init__(self):
        e2i = pickle.load(open(f"{DATA_DIR}/entity2index.pkl", "rb"))
        r2i = pickle.load(open(f"{DATA_DIR}/relation2index.pkl", "rb"))
        self.e2i = dict(e2i)
        self.r2i = {k[1] if isinstance(k, tuple) else k: v for k, v in r2i.items()}
        self.i2e = [None] * len(self.e2i)
        for k, v in self.e2i.items():
            self.i2e[v] = k
        self.i2r = [None] * len(self.r2i)
        for k, v in self.r2i.items():
            self.i2r[v] = k
        self.N, self.R = len(self.i2e), len(self.i2r)
        self.train, self.valid, self.test = (self._load(s) for s in ("train", "valid", "test"))
        self.total = np.concatenate([self.train, self.valid, self.test])
        self.train_degree = np.bincount(
            np.r_[self.train[:, 0], self.train[:, 2]], minlength=self.N
        ).astype(np.int64)
        self.seen = self.train_degree > 0
        self.tails, self.heads = defaultdict(set), defaultdict(set)
        for h, r, t in self.total.tolist():
            self.tails[(h, r)].add(t)
            self.heads[(r, t)].add(h)
        self.names = json.load(open(f"{DATA_DIR}/fp_names_rich.json"))
        self._types = None

    def _load(self, split):
        rows = [l.rstrip("\n").split("\t") for l in open(f"{DATA_DIR}/{split}.tsv") if l.strip()]
        return np.array([[self.e2i[h], self.r2i[r], self.e2i[t]] for h, r, t in rows], dtype=np.int64)

    # ---------------------------------------------------------------- names / types
    def cui(self, i):
        return self.i2e[i]

    def name(self, i):
        return self.names.get(self.i2e[i], {}).get("name", self.i2e[i])

    def type_str(self, i):
        return self.names.get(self.i2e[i], {}).get("type", "")

    def types_of(self, i):
        return set(t.strip() for t in self.type_str(i).split(";") if t.strip())

    def type_mask(self, wanted):
        """bool[N]: node has at least one of the `wanted` UMLS semantic types."""
        wanted = set(wanted)
        return np.array([bool(self.types_of(i) & wanted) for i in range(self.N)])

    def split_of(self, h, r, t):
        for name, arr in (("train", self.train), ("valid", self.valid), ("test", self.test)):
            if ((arr[:, 0] == h) & (arr[:, 1] == r) & (arr[:, 2] == t)).any():
                return name
        return None

    # ---------------------------------------------------------------- known positives
    def known_for(self, side, h=None, r=None, t=None, symmetric=False):
        """Known positives for a query. side='tail': (h, r, ?) ; side='head': (?, r, t).
        symmetric=True also adds partners stored in the other direction (pair stored once)."""
        if side == "tail":
            k = set(self.tails.get((h, r), ()))
            if symmetric:
                k |= self.heads.get((r, h), set())
        else:
            k = set(self.heads.get((r, t), ()))
            if symmetric:
                k |= self.tails.get((t, r), set())
        return k


@lru_cache(maxsize=1)
def get_kg():
    return SuppKG()


# ---------------------------------------------------------------- rank / top-k on a score vector
def rank_of(scores, answer, known, cand_mask=None):
    """Filtered realistic rank of `answer` in a [N] score vector.
    known: iterable of positives to remove (answer itself is kept).
    cand_mask: optional bool[N] restricting candidates (answer always kept)."""
    s = np.asarray(scores, dtype=np.float64).copy()
    target = s[answer]
    kn = [k for k in known if k != answer]
    if kn:
        s[kn] = -np.inf
    if cand_mask is not None:
        s[~cand_mask] = -np.inf
    s[answer] = target
    greater = int((s > target).sum())
    equal = int((s == target).sum()) - 1
    return 1.0 + greater + 0.5 * equal


def topk(scores, k, known, cand_mask=None, exclude=()):
    """Top-k candidate ids (descending score) after removing known positives / non-candidates."""
    s = np.asarray(scores, dtype=np.float64).copy()
    kn = list(known) + list(exclude)
    if kn:
        s[kn] = -np.inf
    if cand_mask is not None:
        s[~cand_mask] = -np.inf
    idx = np.argsort(-s, kind="stable")[:k]
    return [(int(i), float(s[i])) for i in idx]


# ---------------------------------------------------------------- full-rank arrays
def ranks_path(model, seed):
    return f"{OUT_DIR}/ranks_{model}_seed{seed}.npz" if model != "pop" else f"{OUT_DIR}/ranks_pop.npz"


def load_ranks(model, seed=42):
    return np.load(ranks_path(model, seed))["ranks"]


def test_index(kg, h, r, t):
    m = np.where((kg.test[:, 0] == h) & (kg.test[:, 1] == r) & (kg.test[:, 2] == t))[0]
    return int(m[0]) if len(m) else None


# ---------------------------------------------------------------- provenance
def provenance(heads_rels_tails=None):
    """{(h_cui, rel, t_cui): [ {split,pmid,conf,sentence}, ... ]} for the requested triples (or all)."""
    want = set(heads_rels_tails) if heads_rels_tails is not None else None
    out = defaultdict(list)
    with open(f"{DATA_DIR}/fp_provenance.tsv") as f:
        rd = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rd)
        for row in rd:
            if len(row) < 7:
                continue
            key = (row[0], row[1], row[2])
            if want is None or key in want:
                out[key].append({"split": row[3], "pmid": row[4], "conf": float(row[5]), "sentence": row[6]})
    return out


def write_tsv(path, rows, cols):
    with open(path, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)).replace("\t", " ").replace("\n", " ") for c in cols) + "\n")
