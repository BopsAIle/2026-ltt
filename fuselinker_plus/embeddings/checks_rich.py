"""Quality and leak audit of the rich embedding files (plan mục VII). Every number is computed, nothing hard-coded.

Hard checks (status FAIL if any fails):
  names cover node order; order == entity2index.pkl; every .npy has shape (N, dim), finite, L2 = 1 +- 1e-5;
  manifest md5 == file md5; fp_folds.tsv == train rows, folds keep unordered pairs together;
  each fp_texts_rich_<v>.jsonl == verbalize_rich(edges of v) recomputed now;
  every listed neighbour is backed by an edge of that version (relation + direction);
  leak audit by triple + neighbour IDs: full vs valid+test, fold k vs fold_k triples -> 0 violations;
  re-pooling the jsonl from the vector cache reproduces the saved graph-text rows.
Reported: duplicate vectors (Bên 1 / Bên 2), Bên 1 <-> Bên 2 cosine raw and mean-centred,
  matched-negative AUC (same type + degree bin) of cos(h, t) on valid+test.

Usage:  python -m fuselinker_plus.embeddings.checks_rich --data kegg50k|hetionet_aligned|suppkg_v1
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys

import numpy as np

from . import encode as E
from .checks import auc, bin_of, matched_negatives
from .common import dataset_dir, md5_file, node_order, read_split
from .folds import N_FOLDS, read_folds
from .relation_phrases import load_phrases
from .verbalize_rich import as_pool_segments, read_jsonl, unique_edges, verbalize_rich

VERSIONS = ["full"] + [f"fold{k}" for k in range(N_FOLDS)]


# --------------------------------------------------------------------------- pure audits
def _listed(segs: dict) -> dict:
    """node -> {(rel, dir): set(listed neighbour ids)}"""
    out = collections.defaultdict(lambda: collections.defaultdict(set))
    for n, ss in segs.items():
        for s in ss:
            if s["rel"] != "anchor":
                out[n][(s["rel"], s["dir"])].update(s["neighbor_ids"])
    return out


def leak_violations(segs: dict, heldout, phrases) -> int:
    """Held-out (h, r, t) listed in h's (r, out|sym) segment or t's (r, in|sym) segment. Each listing counts once."""
    L = _listed(segs)
    bad = 0
    for h, r, t in heldout:
        if h == t:
            continue
        dh, dt = ("sym", "sym") if "sym" in phrases[r] else ("out", "in")
        bad += (t in L.get(h, {}).get((r, dh), ())) + (h in L.get(t, {}).get((r, dt), ()))
    return bad


def unsupported_listings(segs: dict, edges, phrases) -> int:
    """Listed neighbours with no matching edge (same relation and direction) in `edges`."""
    E_ = unique_edges(edges, phrases)
    bad = 0
    for n, ss in segs.items():
        for s in ss:
            if s["rel"] == "anchor":
                continue
            r, d = s["rel"], s["dir"]
            for x in s["neighbor_ids"]:
                e = (n, r, x) if d == "out" else (x, r, n) if d == "in" else ((n, r, x) if n < x else (x, r, n))
                bad += e not in E_
    return bad


def duplicate_rows(X: np.ndarray, decimals: int = 6) -> int:
    """Rows that are an (almost) exact copy of an earlier row (cos >= 1 - 1e-6 for unit vectors)."""
    return int(len(X) - len(np.unique(np.round(X, decimals), axis=0)))


def centred_cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A - A.mean(0); B = B - B.mean(0)
    A /= np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12)
    B /= np.linalg.norm(B, axis=1, keepdims=True).clip(1e-12)
    return (A * B).sum(1)


# --------------------------------------------------------------------------- dataset run
def run(dataset: str) -> dict:
    d = dataset_dir(dataset)
    order = node_order(dataset)
    N, idx = len(order), {n: i for i, n in enumerate(order)}
    phrases = load_phrases()[dataset]
    train = read_split(dataset, "train")
    heldout = read_split(dataset, "valid") + read_split(dataset, "test")
    manifest = json.load(open(d / "fp_manifest_rich.json"))
    names = json.load(open(d / "fp_names_rich.json"))
    R = {"dataset": dataset, "node_count": N, "hard": {}, "report": {}}
    fails = []

    def check(key, ok, detail):
        R["hard"][key] = {"ok": bool(ok), "detail": detail}
        if not ok:
            fails.append(key)
        print(f"  [{'OK ' if ok else 'FAIL'}] {key}: {detail}", flush=True)

    print(f"== {dataset}")
    check("names_cover_order", list(names) == order, f"{len(names)} names, {N} nodes")
    e2i = d / "entity2index.pkl"
    if e2i.exists():
        m = pickle.load(open(e2i, "rb"))
        check("order_matches_entity2index", all(m.get(n) == i for i, n in enumerate(order)) and len(m) == N, str(e2i.name))

    # md5 of every output listed in the manifest
    bad_md5 = [f for f, h in manifest["md5"].items() if md5_file(d / f) != h]
    check("manifest_md5", not bad_md5, f"{len(manifest['md5'])} files, mismatches {bad_md5}")

    # folds
    folds = read_folds(d / "fp_folds.tsv")
    with open(d / "fp_folds.tsv") as f:
        next(f)
        frows = [tuple(line.rstrip("\n").split("\t")[:3]) for line in f]
    pair_f = collections.defaultdict(set)
    for (h, _, t), k in zip(train, folds):
        pair_f[frozenset((h, t))].add(k)
    check("folds_file", frows == train and all(len(v) == 1 for v in pair_f.values()),
          f"{len(frows)} rows, sizes {dict(collections.Counter(folds))}")
    edges_of = {"full": train, **{f"fold{k}": [e for e, f_ in zip(train, folds) if f_ != k] for k in range(N_FOLDS)}}
    target_of = {"full": heldout, **{f"fold{k}": [e for e, f_ in zip(train, folds) if f_ == k] for k in range(N_FOLDS)}}

    # texts: recomputed == written; supported; no leak
    texts = {}
    for v in VERSIONS:
        texts[v] = read_jsonl(d / f"fp_texts_rich_{v}.jsonl")
        fresh = verbalize_rich(edges_of[v], order, names, phrases)
        check(f"texts_{v}_reproducible", list(texts[v]) == order and all(texts[v][n] == fresh[n] for n in order),
              "jsonl == verbalize_rich(edges)")
        check(f"texts_{v}_supported", unsupported_listings(texts[v], edges_of[v], phrases) == 0,
              "every listed neighbour has an edge in this version")
        nv = leak_violations(texts[v], target_of[v], phrases)
        tgt = "valid+test" if v == "full" else f"fold{v[-1]} triples"
        check(f"leak_{v}", nv == 0, f"{nv} listings of {len(target_of[v])} {tgt}")

    # tables per encoder
    deg = collections.Counter()
    for h, _, t in unique_edges(train, phrases):
        deg[h] += 1; deg[t] += 1
    types = np.array([names[n]["type"] for n in order])
    dbin = bin_of(np.array([deg[n] for n in order]))
    pos = np.array([(idx[h], idx[t]) for h, _, t in heldout if h != t])
    known = {(idx[h], idx[t]) for rows in (train, heldout) for h, _, t in rows}
    neg, fb = matched_negatives(pos, types, dbin, known, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    rows = rng.choice(N, size=min(N, 2000), replace=False)
    for slug, ent in manifest["encoders"].items():
        dim = E.ENCODERS[slug]["dim"]
        tabs = {"name": np.load(d / ent["files"]["name"])}
        tabs.update({v: np.load(d / ent["files"][v]) for v in VERSIONS})
        for k, X in tabs.items():
            nrm = np.linalg.norm(X, axis=1)
            check(f"{slug}_{k}_table", X.shape == (N, dim) and np.isfinite(X).all() and np.abs(nrm - 1).max() <= 1e-5,
                  f"shape {X.shape}, max |norm-1| {np.abs(nrm - 1).max():.1e}")
        cache = E.VectorCache(ent["cache"], dim)
        for v in VERSIONS:
            vec = lambda s: cache.vecs[cache.row[E.md5(s)]]
            bad = sum(not np.allclose(E.pool(as_pool_segments(texts[v][order[i]]), vec), tabs[v][i], atol=1e-4)
                      for i in rows)
            check(f"{slug}_{v}_repool", bad == 0, f"{bad}/{len(rows)} sampled rows differ")
        T, G = tabs["name"], tabs["full"]
        cos = lambda X, P: (X[P[:, 0]] * X[P[:, 1]]).sum(1)
        negp = np.stack([pos[:, 0], neg], 1)
        R["report"][slug] = {
            "duplicate_rows": {k: duplicate_rows(X) for k, X in tabs.items()},
            "cross_view_cos_raw": round(float((T * G).sum(1).mean()), 4),
            "cross_view_cos_centred": round(float(centred_cos(T, G).mean()), 4),
            "matched_auc_valid_test": {"name": round(auc(cos(T, pos), cos(T, negp)), 4),
                                       "graphtext_full": round(auc(cos(G, pos), cos(G, negp)), 4),
                                       "n_pos": int(len(pos)), "negatives_fallback": int(fb)},
            "truncated_strings": ent.get("truncated_strings"),
        }
        print(f"  {slug}: {json.dumps(R['report'][slug])}", flush=True)
    R["report"]["duplicate_profiles"] = N - len({names[n]["profile"] for n in order})
    R["status"] = "FAIL: " + ", ".join(fails) if fails else "PASS"
    with open(d / "fp_checks_rich.json", "w") as f:
        json.dump(R, f, indent=1)
    print(f"  status: {R['status']}")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"])
    a = ap.parse_args()
    sys.exit(0 if run(a.data)["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
