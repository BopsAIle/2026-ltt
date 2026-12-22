"""Summarise PrismLink-Lite vs every baseline on the KEGG-2026 new-edge sets.

Reads case-study/kegg50k/out/<set>__typed2.npz (ranks already stored there, Lite added by
score_new_edges.py --models lite --merge 1) and prints, per prediction direction:
  MRR / H@1 / H@10 for each model family (reciprocal rank averaged over seeds),
  Lite minus each rival, with a bootstrap 95% CI resampled over QUERY ENTITIES (not edges),
  and the same on the synonym-leak-free subset where flags exist.

usage: sum_new_edges.py SET [SET ...]
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
FLAGS = np.load(f"{CS}/out_A4/synleak_flags.npz")


def rr_of(d, fam):
    ks = [x for x in d.files if x == fam or (x.startswith(fam + "_s") and x[len(fam) + 2:].isdigit())]
    return np.mean([1.0 / d[x] for x in ks], 0), len(ks)


def ci_by_entity(x, qn, mask, n=5000, seed=0):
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


for sname in sys.argv[1:]:
    d = np.load(f"{CS}/out/{sname}__typed2.npz")
    tri = d["triples"]
    E = len(tri)
    fams = sorted({k.split("_s")[0] for k in d.files if k not in ("triples", "year")})
    RR = {f: rr_of(d, f) for f in fams}
    others = [f for f in fams if f != "lite"]

    subsets = {"all": np.ones(E, bool)}
    key = sname.replace(">=", "_ge")
    if key in FLAGS.files and len(FLAGS[key]) == E:
        fl = FLAGS[key]
        subsets["synleak-clean"] = ~fl
        subsets["synleak-flagged"] = fl

    for sub, emask in subsets.items():
        for side, lab in ((1, "head->tail  (query = head)"), (0, "tail->head  (query = tail)")):
            sl = slice(side * E, (side + 1) * E)
            qn = tri[:, 0] if side == 1 else tri[:, 2]
            print(f"\n== {sname} [{sub}] {lab}  n_edges={int(emask.sum())}  "
                  f"n_query_entities={len(set(qn[emask].tolist()))}")
            order = sorted(fams, key=lambda f: -RR[f][0][sl][emask].mean())
            for f in order:
                x = RR[f][0][sl][emask]
                star = " *LITE*" if f == "lite" else ""
                print(f"   {f:7s} seeds={RR[f][1]}  MRR {x.mean():.4f}  "
                      f"H@1 {np.mean(1 / x <= 1):.3f}  H@3 {np.mean(1 / x <= 3):.3f}  "
                      f"H@10 {np.mean(1 / x <= 10):.3f}{star}")
            if "lite" not in fams:
                continue
            best = max(others, key=lambda f: RR[f][0][sl][emask].mean())
            for f in others:
                diff = RR["lite"][0][sl] - RR[f][0][sl]
                lo, hi = ci_by_entity(diff, qn, emask)
                w = int((diff[emask] > 0).sum())
                l = int((diff[emask] < 0).sum())
                mark = "   <= best rival" if f == best else ""
                sig = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns")
                print(f"   lite - {f:7s} = {diff[emask].mean():+.4f}  CI95 [{lo:+.4f},{hi:+.4f}]  "
                      f"W/L {w}/{l}  {sig}{mark}")
