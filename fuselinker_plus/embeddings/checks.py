"""Step 8: checks on the generated tables.

Usage:  python -m fuselinker_plus.embeddings.checks --data hetionet_aligned|kegg50k|suppkg_v1
Prints a report, writes <dataset>/fp_checks.json, exits non-zero if an order / leak / shape assert fails.

Assert checks (must pass): row count = node count and order = entity2index.pkl; no NaN; graph-text rows
unit-norm; the full text lists no valid/test triple; the fold-k text lists no pair of fold k.
Measured checks: linked vs random pairs (and row-shuffled control); node-type probe; duplicate rows;
"No known connections" groups; AUC of cosine(h, t) against negatives with the same type and degree bin
as t, per degree bin, for e_txt / graph-text full / graph-text fold; full vs fold on fold edges.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys

import numpy as np

from .common import dataset_dir, md5_file, node_order, read_split
from .encode import VectorCache, cache_dir, graphtext_file, md5, name_file, pool
from .features import columns
from .folds import N_FOLDS, read_folds
from .relation_phrases import load_phrases
from .verbalize import K, degrees, neighbour_lists, render, unique_edges

AUC_BINS = ((0, 0), (1, 2), (3, 10), (11, 50), (51, 10 ** 9))


# --------------------------------------------------------------------------- pure helpers
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(pos == neg) over all (pos, neg) combinations."""
    neg = np.sort(np.asarray(neg, np.float64))
    pos = np.asarray(pos, np.float64)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def bin_of(d: np.ndarray) -> np.ndarray:
    out = np.zeros(len(d), np.int64)
    for i, (a, b) in enumerate(AUC_BINS):
        out[(d >= a) & (d <= b)] = i
    return out


def bin_label(i: int) -> str:
    a, b = AUC_BINS[i]
    return str(a) if a == b else (f"{a}-{b}" if b < 10 ** 9 else f">{a - 1}")


def matched_negatives(pos: np.ndarray, types: np.ndarray, dbin: np.ndarray, known: set, rng,
                      tries: int = 30) -> tuple[np.ndarray, int]:
    """For each positive (h, t): a node with the same type and degree bin as t, != h, != t, not linked to h.
    Falls back to same type only, then any node. Returns (negatives, number of fallbacks)."""
    N = len(types)
    by_tb, by_t = collections.defaultdict(list), collections.defaultdict(list)
    for i in range(N):
        by_tb[(types[i], dbin[i])].append(i); by_t[types[i]].append(i)
    by_tb = {k: np.array(v) for k, v in by_tb.items()}
    by_t = {k: np.array(v) for k, v in by_t.items()}

    def ok(h, t, c):
        return c != h and c != t and (h, c) not in known and (c, h) not in known

    def draw(h, t, pool):
        for _ in range(tries):
            c = int(pool[rng.integers(len(pool))])
            if ok(h, t, c):
                return c
        valid = [int(c) for c in pool if ok(h, t, int(c))]
        return valid[rng.integers(len(valid))] if valid else None

    neg, fb = np.zeros(len(pos), np.int64), 0
    for j, (h, t) in enumerate(pos):
        c = draw(h, t, by_tb[(types[t], dbin[t])])
        if c is None:
            fb += 1
            c = draw(h, t, by_t[types[t]])
            if c is None:
                c = draw(h, t, np.arange(N))
        neg[j] = c
    return neg, fb


def listed_pairs(lists) -> set:
    return {frozenset((n, x)) for n, segs in lists.items() for _, _, top, _ in segs for x in top}


def listed_triples(lists) -> set:
    out = set()
    for n, segs in lists.items():
        for r, d, top, _ in segs:
            for x in top:
                if d == "out":
                    out.add((n, r, x))
                elif d == "in":
                    out.add((x, r, n))
                else:
                    out.add((n, r, x)); out.add((x, r, n))
    return out


def repool_mismatch(texts: dict, order, table: np.ndarray, vec_of, rows, atol: float = 1e-4) -> int:
    """Number of sampled rows whose saved vector differs from re-pooling the (recomputed) texts."""
    return sum(not np.allclose(pool(texts[order[i]], vec_of), table[i], atol=atol) for i in rows)


# --------------------------------------------------------------------------- probe
def type_probe(X: np.ndarray, labels: list[str], min_count: int = 20, seed: int = 0, steps: int = 3000) -> dict:
    """Softmax-regression probe (torch, full batch) on types with >= min_count nodes; 80/20 node split."""
    import torch
    cnt = collections.Counter(labels)
    keep = np.array([cnt[l] >= min_count for l in labels])
    classes = sorted({l for l, k in zip(labels, keep) if k})
    y = np.array([classes.index(l) for l, k in zip(labels, keep) if k])
    Xk = X[keep]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y)); cut = int(0.8 * len(y))
    # standardise with the probe-train statistics: unit-norm text vectors share a large mean direction and
    # an unscaled linear probe underfits badly (0.34 vs 0.99 on the synthetic test)
    mu, sd = Xk[perm[:cut]].mean(0), Xk[perm[:cut]].std(0) + 1e-8
    Xk = (Xk - mu) / sd
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.tensor(Xk, dtype=torch.float32, device=dev); yt = torch.tensor(y, device=dev)
    tr, te = torch.tensor(perm[:cut], device=dev), torch.tensor(perm[cut:], device=dev)
    torch.manual_seed(seed)
    lin = torch.nn.Linear(X.shape[1], len(classes)).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(Xt[tr]), yt[tr]).backward()
        opt.step()
    with torch.no_grad():
        acc = (lin(Xt[te]).argmax(1) == yt[te]).float().mean().item()
    majority = np.bincount(y[perm[cut:]]).max() / (len(y) - cut)
    return {"classes": len(classes), "nodes": int(keep.sum()), "accuracy": acc, "majority": float(majority)}


# --------------------------------------------------------------------------- dataset report
def matched_auc(X, pos, neg, bins) -> dict:
    sp = (X[pos[:, 0]] * X[pos[:, 1]]).sum(1)
    sn = (X[pos[:, 0]] * X[neg]).sum(1)
    out = {"all": {"n": int(len(pos)), "auc": auc(sp, sn)}}
    for b in range(len(AUC_BINS)):
        m = bins == b
        if m.sum() >= 20:
            out[bin_label(b)] = {"n": int(m.sum()), "auc": auc(sp[m], sn[m])}
    return out


def run(dataset: str) -> tuple[dict, list[str]]:
    d = dataset_dir(dataset)
    order = node_order(dataset); N = len(order); idx = {n: i for i, n in enumerate(order)}
    names = json.load(open(d / "fp_names.json"))
    phrases = load_phrases()[dataset]
    train, valid, test = (read_split(dataset, s) for s in ("train", "valid", "test"))
    folds = read_folds(d / "fp_folds.tsv")
    manifest = json.load(open(d / "fp_manifest.json"))
    slugs = sorted(manifest["encoders"])
    VERS = ["full"] + [f"fold{k}" for k in range(N_FOLDS)]
    fails, R = [], {"dataset": dataset, "nodes": N, "encoders": slugs}

    def check(cond, msg):
        if not cond:
            fails.append(msg)
        return bool(cond)

    # 1. order / shapes / NaN / norms / manifest md5
    with open(d / "entity2index.pkl", "rb") as f:
        e2i = pickle.load(f)
    check(e2i == {n: i for i, n in enumerate(order)}, "node order != entity2index.pkl")
    feats = {v: np.load(d / f"fp_graphfeat_{v}.npy") for v in VERS}
    emb = {s: {"name": np.load(d / name_file(s)), **{v: np.load(d / graphtext_file(s, v)) for v in VERS}} for s in slugs}
    R["shapes"] = {**{f"graphfeat_{v}": list(X.shape) for v, X in feats.items()},
                   **{f"{s}:{k}": list(X.shape) for s in slugs for k, X in emb[s].items()}}
    for k, X in [(f"graphfeat_{v}", X) for v, X in feats.items()] + \
                [(f"{s}:{k}", X) for s in slugs for k, X in emb[s].items()]:
        check(X.shape[0] == N, f"{k}: {X.shape[0]} rows != {N} nodes")
        check(np.isfinite(X).all(), f"{k}: non-finite values")
        if not k.startswith("graphfeat"):
            check(np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3), f"{k}: rows not unit norm")
    held = valid + test
    check(all(h in idx and t in idx for h, _, t in held), "a valid/test node has no row")
    bad = [f for f, m in manifest["outputs"].items() if md5_file(d / f) != m]
    R["manifest_md5_mismatch"] = bad
    check(not bad, f"files changed since fp_manifest.json: {bad}")

    # 2. leak asserts on the text content (neighbour ids actually listed, K = 5)
    lists_full, deg_full = neighbour_lists(train, order, phrases, K, names)
    held_tri = unique_edges(held, phrases)
    tr_tri = unique_edges(train, phrases)
    lt = listed_triples(lists_full)
    leak_tri = {x for x in held_tri - tr_tri if x in lt}
    R["leak_full_text_heldout_triples"] = len(leak_tri)
    check(len(leak_tri) == 0, f"full text lists {len(leak_tri)} valid/test triples")
    R["dataset_inherent_overlap"] = {
        "heldout_triples_also_in_train": len(held_tri & tr_tri),
        "heldout_pairs_also_in_train": len({frozenset((h, t)) for h, _, t in held} &
                                           {frozenset((h, t)) for h, _, t in train})}
    R["leak_fold_text_fold_pairs"] = {}
    fold_lists = {}
    for k in range(N_FOLDS):
        kept = [tr for tr, f in zip(train, folds) if f != k]
        fold_lists[k], _ = neighbour_lists(kept, order, phrases, K, names)
        fk_pairs = {frozenset((h, t)) for (h, _, t), f in zip(train, folds) if f == k}
        n = len(listed_pairs(fold_lists[k]) & fk_pairs)
        R["leak_fold_text_fold_pairs"][f"fold{k}"] = n
        check(n == 0, f"fold{k} text lists {n} pairs of fold {k}")

    # 2b. the written files are the ones these lists describe: jsonl == recomputed full text, and sampled
    #     rows of every table re-pool from that encoder's vector cache to the saved vector
    texts = {"full": render(lists_full, order, names, phrases)}
    texts.update({f"fold{k}": render(fold_lists[k], order, names, phrases) for k in range(N_FOLDS)})
    with open(d / "fp_texts_full.jsonl") as f:
        jl = [json.loads(line) for line in f]
    check([r["node"] for r in jl] == order and all([tuple(x) for x in r["segments"]] == texts["full"][r["node"]]
                                                   for r in jl), "fp_texts_full.jsonl != recomputed full text")
    own = sum(names[n]["name"].strip().lower() in {names[x]["name"].strip().lower() for _, _, top, _ in lists_full[n]
                                                  for x in top} for n in order)
    R["own_name_listed"] = own
    check(own == 0, f"{own} nodes list a neighbour with their own name")
    sample = np.random.default_rng(1).choice(N, size=min(500, N), replace=False)
    R["repool_mismatch"] = {}
    for s in slugs:
        cache = VectorCache(cache_dir(s))
        vec_of = lambda x, c=cache: c.vecs[c.row[md5(x)]].astype(np.float32)
        mm = {}
        for v, tx in texts.items():
            try:
                mm[v] = repool_mismatch(tx, order, emb[s][v], vec_of, sample)
            except KeyError:
                mm[v] = -1                                 # a segment is not in the cache: table is stale
            check(mm[v] == 0, f"{s}:{v}: {mm[v]} sampled rows do not match the recomputed text")
        try:
            mm["name"] = sum(not np.allclose(vec_of(names[order[i]]["name"]) / np.linalg.norm(vec_of(names[order[i]]["name"])),
                                             emb[s]["name"][i], atol=1e-4) for i in sample)
        except KeyError:
            mm["name"] = -1
        check(mm["name"] == 0, f"{s}:name: {mm['name']} sampled rows do not match fp_names.json")
        R["repool_mismatch"][s] = mm

    # 2c. features: nodes with no edge in a version must be indistinguishable apart from no_name
    #     (otherwise a fold table marks the endpoints of its masked edges)
    cols = columns(phrases)
    R["zero_degree_feature_columns_varying"] = {}
    for v in VERS:
        e = train if v == "full" else [tr for tr, f in zip(train, folds) if f != int(v[4:])]
        dv = degrees(unique_edges(e, phrases))
        zero = np.array([dv.get(n, 0) == 0 for n in order])
        X = feats[v]
        vary = [c for i, c in enumerate(cols) if c != "no_name" and zero.any() and np.ptp(X[zero, i]) > 0]
        R["zero_degree_feature_columns_varying"][v] = vary
        check(not vary, f"graphfeat_{v}: columns {vary} separate zero-degree nodes")

    # 3-6. measurements per encoder; random pairs and matched negatives are shared by all encoders
    rng = np.random.default_rng(0)
    pos = np.array([(idx[h], idx[t]) for h, _, t in held])
    rnd = rng.integers(N, size=(len(pos), 2))
    perm = rng.permutation(N)
    cos = lambda X, P: (X[P[:, 0]] * X[P[:, 1]]).sum(1)
    labels = [names[n]["type"] for n in order]
    tid = {t: i for i, t in enumerate(sorted(set(labels)))}
    types = np.array([tid[l] for l in labels])
    dvec = np.array([deg_full.get(n, 0) for n in order])
    known = {(idx[h], idx[t]) for h, _, t in train + valid + test}
    neg, fb = matched_negatives(pos, types, bin_of(dvec), known, rng)
    pbins = bin_of(np.minimum(dvec[pos[:, 0]], dvec[pos[:, 1]]))
    fold_sets = []
    for k in range(N_FOLDS):
        fk = np.array([(idx[h], idx[t]) for (h, _, t), f in zip(train, folds) if f == k])
        dk = degrees(unique_edges([tr for tr, f in zip(train, folds) if f != k], phrases))
        dkv = np.array([dk.get(n, 0) for n in order])
        nk, _ = matched_negatives(fk, types, bin_of(dkv), known, rng)
        fold_sets.append((fk, nk, bin_of(np.minimum(dkv[fk[:, 0]], dkv[fk[:, 1]]))))
    R["negative_fallbacks"] = fb
    train_nodes = set(deg_full)
    held_nodes = {x for h, _, t in held for x in (h, t)}
    noconn = [n for n in order if not lists_full[n]]
    R["no_known_connections"] = {"total": len(noconn),
                                 "in_train_without_edges": sum(n in train_nodes for n in noconn),
                                 "only_valid_test": sum(n not in train_nodes and n in held_nodes for n in noconn)}
    R["per_encoder"] = {}
    for s in slugs:
        G, T = emb[s]["full"], emb[s]["name"]
        Gs = G[perm]
        P = {"linked_vs_random_auc": {"graphtext_full": auc(cos(G, pos), cos(G, rnd)),
                                      "graphtext_full_rows_shuffled": auc(cos(Gs, pos), cos(Gs, rnd)),
                                      "name": auc(cos(T, pos), cos(T, rnd))},
             "type_probe": {"graphtext_full": type_probe(G, labels), "name": type_probe(T, labels)},
             "duplicate_rows": {k: int(N - len(np.unique(np.round(X, 5), axis=0))) for k, X in (("name", T), ("graphtext_full", G))},
             "matched_auc_heldout": {"name": matched_auc(T, pos, neg, pbins), "graphtext_full": matched_auc(G, pos, neg, pbins)},
             "matched_auc_fold_edges": {"fold_text": [matched_auc(emb[s][f"fold{k}"], *fold_sets[k]) for k in range(N_FOLDS)],
                                        "full_text": [matched_auc(G, *fold_sets[k]) for k in range(N_FOLDS)],
                                        "name": [matched_auc(T, *fold_sets[k]) for k in range(N_FOLDS)]}}
        R["per_encoder"][s] = P
    R["failed_asserts"] = fails
    return R, fails


def fmt(R: dict) -> str:
    L = [f"## checks: {R['dataset']} ({R['nodes']} nodes; encoders {R['encoders']})",
         f"  asserts failed: {len(R['failed_asserts'])} {R['failed_asserts']}",
         f"  leak: full text lists held-out triples = {R['leak_full_text_heldout_triples']}; "
         f"fold text lists own-fold pairs = {R['leak_fold_text_fold_pairs']}",
         f"  dataset-inherent overlap (not caused by us): {R['dataset_inherent_overlap']}",
         f"  files: manifest md5 mismatch {R['manifest_md5_mismatch']}; re-pool mismatches {R['repool_mismatch']}; "
         f"own name listed {R['own_name_listed']}; varying zero-degree feature cols {R['zero_degree_feature_columns_varying']}",
         f"  no known connections: {R['no_known_connections']}; matched-negative fallbacks: {R['negative_fallbacks']}"]
    for s, P in R["per_encoder"].items():
        lv, tp = P["linked_vs_random_auc"], P["type_probe"]
        L.append(f"  [{s}] linked-vs-random AUC: name {lv['name']:.3f}, graphtext {lv['graphtext_full']:.3f} "
                 f"(shuffled {lv['graphtext_full_rows_shuffled']:.3f}); type probe: name {tp['name']['accuracy']:.3f}, "
                 f"graphtext {tp['graphtext_full']['accuracy']:.3f} (majority {tp['name']['majority']:.3f}, "
                 f"{tp['name']['classes']} classes); duplicate rows {P['duplicate_rows']}")
        keys = list(P["matched_auc_heldout"]["graphtext_full"])
        L.append(f"    matched AUC valid+test   {'':10s}" + "".join(f"{k:>9s}" for k in keys))
        for inp in ("name", "graphtext_full"):
            row = P["matched_auc_heldout"][inp]
            L.append(f"      {inp:31s}" + "".join((f"{row[k]['auc']:.3f}" if k in row else "").rjust(9) for k in keys))
        fr = P["matched_auc_fold_edges"]
        keys = list(fr["fold_text"][0])
        L.append(f"    matched AUC fold edges (mean){'':5s}" + "".join(f"{k:>9s}" for k in keys))
        for inp in ("name", "fold_text", "full_text"):
            vals = [np.mean([f[k]["auc"] for f in fr[inp] if k in f]) if any(k in f for f in fr[inp]) else None for k in keys]
            L.append(f"      {inp:31s}" + "".join((f"{v:.3f}" if v is not None else "").rjust(9) for v in vals))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["hetionet_aligned", "kegg50k", "suppkg_v1"])
    a = ap.parse_args()
    R, fails = run(a.data)
    with open(dataset_dir(a.data) / "fp_checks.json", "w") as f:
        json.dump(R, f, indent=1)
    print(fmt(R))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
