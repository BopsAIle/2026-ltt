"""D3 — where PrismLink-Lite's advantage actually lives.

Takes the untyped test ranks of every rival (same files as deep_rivals.py), restricts to one
relation, and splits the queries by the properties that decide whether a cheap method CAN work:

  * is there a path of length <= 2 between query and answer in the train graph?
    (PPR / Adamic-Adar / path-count have nothing to go on without one)
  * how many train edges does the ANSWER have? (rare answers = the ones worth predicting)
  * how many train edges does the QUERY have? (a sparsely-studied drug or gene = the practical case)

For each cell: Lite, the best rival in that cell, and the paired difference with a bootstrap CI
over query entities.

usage: deep_slices.py REL [REL ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import scipy.sparse as sp

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata  # noqa: E402

kg = fdata.load_kg("kegg50k")
te = np.asarray(kg.test_data, dtype=np.int64)
tr = np.asarray(kg.train_data, dtype=np.int64)
E, N = len(te), kg.num_nodes
deg = np.asarray(kg.train_degree, dtype=np.int64)
rel2id = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}

und = np.r_[tr[:, [0, 2]], tr[:, [2, 0]]]
A = sp.csr_matrix((np.ones(len(und), np.float32), (und[:, 0], und[:, 1])), shape=(N, N))
A.data[:] = 1.0
A2 = (A @ A).tocsr()

best: dict[str, tuple] = {}
for f in glob.glob(f"{ROOT}/baselines_kge/out/results*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r["data"] != "kegg50k" or r.get("tag") == "smoke":
            continue
        if r["model"] not in best or r["best_valid_mrr"] > best[r["model"]][0]:
            best[r["model"]] = (r["best_valid_mrr"], r["dim"], r["lr"], r["reg"])

RR: dict[str, np.ndarray] = {}


def add(name, paths, key="ranks"):
    got = [1.0 / np.load(p)[key] for p in paths
           if os.path.exists(p) and len(np.load(p)[key]) == 2 * E]
    if got:
        RR[name] = np.mean(got, 0)


for m, (_, dim, lr, reg) in best.items():
    add(m, [f"{ROOT}/baselines_kge/out/ranks/kegg50k__{m}__s{s}_d{dim}_lr{lr}_reg{reg}.npz"
            for s in (42, 43, 44)])
add("PrismLink-Lite", [f"{ROOT}/prismlink_lite/out/ranks/kegg50k__FuseLinkerV2_pubmedbert__s{s}_cs.npz"
                       for s in (42, 43, 44)])
add("PrismLink", [f"{ROOT}/fuselinker_v2/out/ranks/kegg50k__FuseLinkerV2_pubmedbert__s{s}_v2_best.npz"
                  for s in (42, 43, 44)])
add("KLaR", [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__klar_s{s}.npz" for s in (42, 43, 44)])
add("pop", [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__pop.npz"])
for b in ("pc", "aa", "textcos", "nncopy"):
    add(b, [f"{ROOT}/case-study/kegg50k/ranks_test/kegg50k__struct_{b}.npz"])
for b in ("ppr", "pprrw"):
    add(b, [f"{ROOT}/case-study/kegg50k/out/kegg_test__typed2_A3.npz"], key=b)

LITE = "PrismLink-Lite"
rivals = [k for k in RR if k != LITE]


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
    emask = te[:, 1] == rid
    print("\n" + "#" * 108)
    print(f"# {rname}  — where the advantage lives ({int(emask.sum())} test edges)")
    print("#" * 108)
    for side, lab, qcol, acol in ((1, "head -> tail", 0, 2), (0, "tail -> head", 2, 0)):
        off = side * E
        q, a = te[:, qcol], te[:, acol]
        hop2 = np.asarray(A2[q, a]).ravel() > 0
        direct = np.asarray(A[q, a]).ravel() > 0
        qd, ad = deg[q], deg[a]
        CELLS = [
            ("tất cả", emask),
            ("có đường <=2 bước", emask & hop2),
            ("KHÔNG có đường <=2 bước", emask & ~hop2),
            ("không có cạnh trực tiếp", emask & ~direct),
            ("đáp án hiếm (deg<=5)", emask & (ad <= 5)),
            ("đáp án deg 6-20", emask & (ad > 5) & (ad <= 20)),
            ("đáp án phổ biến (deg>20)", emask & (ad > 20)),
            ("truy vấn ít dữ liệu (deg<=5)", emask & (qd <= 5)),
            ("truy vấn deg>20", emask & (qd > 20)),
        ]
        print(f"\n== {lab}")
        print(f"   {'lát cắt':<30}{'n':>5}  {'Lite':>8}  {'đối thủ mạnh nhất':>26}  {'chênh lệch [CI95]':>26}")
        for cname, m in CELLS:
            n = int(m.sum())
            if n < 20:
                continue
            lv = RR[LITE][off:off + E][m].mean()
            bk = max(rivals, key=lambda k: RR[k][off:off + E][m].mean())
            bv = RR[bk][off:off + E][m].mean()
            d = RR[LITE][off:off + E] - RR[bk][off:off + E]
            lo, hi = ci(d, q, m)
            flag = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns")
            print(f"   {cname:<30}{n:>5}  {lv:>8.4f}  {bk:>14s} {bv:>7.4f}  "
                  f"{d[m].mean():>+8.4f} [{lo:+.4f},{hi:+.4f}] {flag}")
