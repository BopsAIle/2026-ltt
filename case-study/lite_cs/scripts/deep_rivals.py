"""D1 — the hard stress test: PrismLink-Lite against every rival we have, per relation.

The slot-constrained protocol of confirm.py only let Lite face 7 non-learned baselines. Here Lite
faces, on the SAME untyped full-filtered protocol used for Table 1 of the paper (ranks dumped during
each model's own test pass, aligned with kg.test_data):

  * 10 tuned classic KGE models (best valid config, 3 seeds): RGCN, ComplEx, DistMult, Analogy,
    TransE, RotatE, RESCAL, ConvE, TransR, ProjE   -- baselines_kge/out/ranks
  * PrismLink (FL++ v2, 3 seeds) and FL++ v1 (3 seeds) and KLaR (3 seeds)
  * the 7 non-learned baselines, re-ranked untyped by case-study/kegg50k/ranks_test

Everything is sliced to one relation, and the bootstrap resamples QUERY ENTITIES.

usage: deep_rivals.py REL [REL ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata  # noqa: E402

kg = fdata.load_kg("kegg50k")
te = np.asarray(kg.test_data, dtype=np.int64)
E = len(te)
rel = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]
rel2id = {r: i for i, r in enumerate(rel)}

# ---------------------------------------------------------------- best classic-KGE config
best: dict[str, tuple] = {}
for f in glob.glob(f"{ROOT}/baselines_kge/out/results*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r["data"] != "kegg50k" or r.get("tag") == "smoke":
            continue
        k = r["model"]
        if k not in best or r["best_valid_mrr"] > best[k][0]:
            best[k] = (r["best_valid_mrr"], r["dim"], r["lr"], r["reg"])

RR: dict[str, list[np.ndarray]] = {}


def add(name, paths, key="ranks"):
    got = []
    for p in paths:
        if os.path.exists(p):
            d = np.load(p)
            r = d[key]
            if len(r) == 2 * E:
                got.append(1.0 / r)
    if got:
        RR[name] = got


for m, (_, dim, lr, reg) in best.items():
    add(m, [f"{ROOT}/baselines_kge/out/ranks/kegg50k__{m}__s{s}_d{dim}_lr{lr}_reg{reg}.npz"
            for s in (42, 43, 44)])

add("PrismLink-Lite", [f"{ROOT}/prismlink_lite/out/ranks/kegg50k__FuseLinkerV2_pubmedbert__s{s}_cs.npz"
                       for s in (42, 43, 44)])
add("PrismLink", [f"{ROOT}/fuselinker_v2/out/ranks/kegg50k__FuseLinkerV2_pubmedbert__s{s}_v2_best.npz"
                  for s in (42, 43, 44)])
add("FL++v1", [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__flpp_s{s}.npz" for s in (42, 43, 44)])
add("KLaR", [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__klar_s{s}.npz" for s in (42, 43, 44)])
add("pop", [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__pop.npz"])
for b in ("pc", "aa", "textcos", "nncopy"):
    add(b, [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__struct_{b}.npz"])
for b in ("ppr", "pprrw"):
    add(b, [f"{ROOT}/case-study/kegg50k/out/kegg_test__typed2_A3.npz"], key=b)

MEAN = {k: np.mean(v, 0) for k, v in RR.items()}
NSEED = {k: len(v) for k, v in RR.items()}
LITE = "PrismLink-Lite"
assert LITE in MEAN, "Lite ranks missing"


def ci(x, qn, mask, n=5000, seed=0):
    g = defaultdict(list)
    for i in np.where(mask)[0]:
        g[int(qn[i])].append(i)
    G = [np.array(v) for v in g.values()]
    if not G:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    s = np.array([x[v].sum() for v in G])
    c = np.array([len(v) for v in G])
    idx = rng.integers(0, len(G), (n, len(G)))
    return tuple(np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5]))


for rname in sys.argv[1:]:
    rid = rel2id[rname]
    em = te[:, 1] == rid
    print("\n" + "#" * 104)
    print(f"# {rname}   (untyped full-filtered protocol, {int(em.sum())} test edges)")
    print("#" * 104)
    for side, lab, qcol in ((1, "head -> tail", 0), (0, "tail -> head", 2)):
        sl = slice(side * E, (side + 1) * E)
        qn = te[:, qcol]
        print(f"\n== {lab}   n_edges={int(em.sum())}  n_query_entities={len(set(qn[em].tolist()))}")
        rows = []
        for k, v in MEAN.items():
            x = v[sl][em]
            rows.append((k, x.mean(), np.mean(1 / x <= 1), np.mean(1 / x <= 3), np.mean(1 / x <= 10)))
        rows.sort(key=lambda r: -r[1])
        for i, (k, m, h1, h3, h10) in enumerate(rows, 1):
            print(f"  {i:>2}. {k:16s} seeds={NSEED[k]}  MRR {m:.4f}  H@1 {h1:.3f}  H@3 {h3:.3f}  "
                  f"H@10 {h10:.3f}" + ("   <<<" if k == LITE else ""))
        pos = [r[0] for r in rows].index(LITE) + 1
        print(f"  --> PrismLink-Lite ranks {pos} of {len(rows)}")
        rival = [r[0] for r in rows if r[0] != LITE]
        topk = rival[:5]
        print(f"  paired comparison against the 5 strongest rivals:")
        for k in topk:
            d = MEAN[LITE][sl] - MEAN[k][sl]
            lo, hi = ci(d, qn, em)
            sig = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns  ")
            print(f"     Lite - {k:16s} = {d[em].mean():+.4f}  CI95 [{lo:+.4f},{hi:+.4f}]  "
                  f"W/L {int((d[em]>0).sum())}/{int((d[em]<0).sum())}  {sig}")
