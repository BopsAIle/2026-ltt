"""Bên 2 — graph-text per node (plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md, mục IV).

Pure function of ONE edge list (train for `full`, train \\ fold_k for `fold{k}`); every degree, count and
neighbour ranking is computed on that same edge list. Per node a list of segments
    {"rel": "anchor" | relation, "dir": None | "out" | "in" | "sym", "weight": n, "neighbor_ids": [...], "text": str}
Segment 0 is the anchor (weight max(1, d)); relation segments follow, larger groups first (weight n_r).
Pooling weight of a segment = log(1 + weight).

Usage:  python -m fuselinker_plus.embeddings.verbalize_rich --data kegg50k|hetionet_aligned|suppkg_v1
"""
from __future__ import annotations

import argparse
import collections
import json
import random

from .common import dataset_dir, node_order, read_split
from .relation_phrases import load_phrases

K = 5
N_HUBS = 2


def unique_edges(edges, phrases) -> set:
    """Deduplicate; symmetric relations canonicalised so (a,r,b) == (b,r,a); self-loops dropped."""
    out = set()
    for h, r, t in edges:
        if h == t:
            continue
        if "sym" in phrases[r] and t < h:          # KeyError on an unknown relation (intended)
            h, t = t, h
        out.add((h, r, t))
    return out


def role(d: int) -> str:
    if d <= 1:
        return "leaf node"
    if d <= 5:
        return "sparse node"
    if d <= 50:
        return "moderate-degree bridge"
    return "hub node"


def _conn(n: int) -> str:
    return f"{n} connection" if n == 1 else f"{n} connections"


def anchor_text(name: str, typ: str, d: int, n_in: int, n_out: int, n_sym: int, directed_graph: bool) -> str:
    if d == 0:
        return f"Graph Context: Node '{name}' ({typ}) is an isolated entity with 0 connections in the training network."
    parts = []
    if directed_graph:
        parts += [f"in: {n_in}", f"out: {n_out}"]
    if n_sym or not directed_graph:
        parts.append(f"undirected: {n_sym}")
    parts.append(f"role: {role(d)}")
    return f"Graph Context: Node '{name}' ({typ}) has {_conn(d)} ({', '.join(parts)})."


def select_neighbours(cand, deg, idx, k: int = K, n_hubs: int = N_HUBS) -> tuple[list, list]:
    """(specific, hubs). n <= k: everything as 'specific' sorted by (deg, idx).
    Otherwise 2 hubs by (-deg, idx), then the k-2 lowest-degree of the rest by (deg, idx)."""
    if len(cand) <= k:
        return sorted(cand, key=lambda x: (deg[x], idx[x])), []
    hubs = sorted(cand, key=lambda x: (-deg[x], idx[x]))[:n_hubs]
    rest = [x for x in cand if x not in set(hubs)]
    return sorted(rest, key=lambda x: (deg[x], idx[x]))[: k - n_hubs], hubs


def verbalize_rich(edges, order, names, phrases, k: int = K) -> dict[str, list[dict]]:
    ue = unique_edges(edges, phrases)
    idx = {n: i for i, n in enumerate(order)}
    deg, n_in, n_out, n_sym = (collections.Counter() for _ in range(4))
    groups = collections.defaultdict(lambda: collections.defaultdict(set))
    for h, r, t in ue:
        deg[h] += 1; deg[t] += 1
        if "sym" in phrases[r]:
            n_sym[h] += 1; n_sym[t] += 1
            groups[h][(r, "sym")].add(t); groups[t][(r, "sym")].add(h)
        else:
            n_out[h] += 1; n_in[t] += 1
            groups[h][(r, "out")].add(t); groups[t][(r, "in")].add(h)
    directed_graph = any("sym" not in p for p in phrases.values())
    key = lambda n: names[n]["name"].strip().lower()

    out = {}
    for n in order:
        rec = names[n]
        segs = []
        for (r, d), nb in groups.get(n, {}).items():
            cand = [x for x in nb if key(x) != key(n)]
            if not cand:
                continue
            spec, hubs = select_neighbours(cand, deg, idx, k)
            listed = "; ".join(names[x]["name"] for x in spec)
            if hubs:
                listed += "; general hubs: " + "; ".join(names[x]["name"] for x in hubs)
            segs.append({"rel": r, "dir": d, "weight": len(cand), "neighbor_ids": spec + hubs,
                         "text": f"{phrases[r][d]} ({_conn(len(cand))}): {listed}."})
        segs.sort(key=lambda s: (-s["weight"], s["text"]))
        d_n = deg[n]
        anchor = {"rel": "anchor", "dir": None, "weight": max(1, d_n), "neighbor_ids": [],
                  "text": anchor_text(rec["name"], rec["type"], d_n, n_in[n], n_out[n], n_sym[n], directed_graph)}
        out[n] = [anchor] + segs
    return out


def as_pool_segments(segs: list[dict]) -> list[tuple[str, int]]:
    """[(text, weight)] for encode.pool (weight w -> log(1 + w))."""
    return [(s["text"], s["weight"]) for s in segs]


def write_jsonl(path, order, texts) -> None:
    with open(path, "w") as f:
        for i, n in enumerate(order):
            f.write(json.dumps({"index": i, "node": n, "segments": texts[n]}, ensure_ascii=False) + "\n")


def read_jsonl(path) -> dict[str, list[dict]]:
    with open(path) as f:
        return {(r := json.loads(line))["node"]: r["segments"] for line in f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"])
    ap.add_argument("--samples", type=int, default=8)
    a = ap.parse_args()
    order = node_order(a.data)
    names = json.load(open(dataset_dir(a.data) / "fp_names_rich.json"))
    texts = verbalize_rich(read_split(a.data, "train"), order, names, load_phrases()[a.data])
    for n in random.Random(0).sample(order, a.samples):
        print(n)
        for s in texts[n]:
            print(f"   [w={s['weight']}] {s['text']}")


if __name__ == "__main__":
    main()
