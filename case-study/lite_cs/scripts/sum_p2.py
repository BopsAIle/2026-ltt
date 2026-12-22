"""CS10 / P2: PrismLink-Lite on DISEASE_GENE edges KEGG added AFTER the Kegg50k snapshot.

Set `dg_dated` = new DISEASE_GENE edges carrying the year of their first citation.
Pre-registered slice: year >= 2019 AND not flagged by a4_synleak.py (gene synonyms that encode a
disease-series code of the query disease are usually assigned after the link is published, so they
leak the answer into the text).

usage: sum_p2.py
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
d = np.load(f"{CS}/out/dg_dated__typed2.npz")
tri, year = d["triples"], d["year"]
E = len(tri)
m2019 = year >= 2019
flag_sub = np.load(f"{CS}/out_A4/synleak_flags.npz")["dg_dated_ge2019"]
a4 = np.load(f"{CS}/out_A4/dg_dated>=2019__side1.npz")["triples"]
assert np.array_equal(a4, tri[m2019])
flag = np.zeros(E, bool)
flag[np.where(m2019)[0]] = flag_sub

fams = sorted({k.split("_s")[0] for k in d.files if k not in ("triples", "year")})


def rr(f):
    ks = [x for x in d.files if x == f or (x.startswith(f + "_s") and x[len(f) + 2:].isdigit())]
    return np.mean([1.0 / d[x] for x in ks], 0), len(ks)


RR = {f: rr(f) for f in fams}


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


SUBS = [
    ("PREREG: year>=2019, synleak-clean", m2019 & ~flag),
    ("year>=2019, all (leak not removed)", m2019),
    ("all years, synleak-clean", ~flag),
    ("all years, all", np.ones(E, bool)),
]

for sub, em in SUBS:
    for side, lab in ((0, "gene -> disease  (PRE-REGISTERED direction)"), (1, "disease -> gene")):
        sl = slice(side * E, (side + 1) * E)
        qn = tri[:, 0] if side == 1 else tri[:, 2]
        print("=" * 96)
        print(f"== dg_dated [{sub}]  {lab}")
        print(f"   n_edges={int(em.sum())}  n_query_entities={len(set(qn[em].tolist()))}")
        print("=" * 96)
        order = sorted(fams, key=lambda f: -RR[f][0][sl][em].mean())
        for i, f in enumerate(order, 1):
            x = RR[f][0][sl][em]
            print(f"   {i:>2}. {f:7s} seeds={RR[f][1]}  MRR {x.mean():.4f}  "
                  f"H@1 {np.mean(1/x <= 1):.3f}  H@3 {np.mean(1/x <= 3):.3f}  "
                  f"H@10 {np.mean(1/x <= 10):.3f}" + ("   *LITE*" if f == "lite" else ""))
        print(f"   --> Lite rank among {len(fams)} methods: {order.index('lite')+1}")
        others = [f for f in fams if f != "lite"]
        best = max(others, key=lambda f: RR[f][0][sl][em].mean())
        for f in others:
            x = RR["lite"][0][sl] - RR[f][0][sl]
            lo, hi = ci(x, qn, em)
            sig = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns  ")
            print(f"   lite - {f:7s} = {x[em].mean():+.4f}  CI95 [{lo:+.4f},{hi:+.4f}]  {sig}"
                  + ("   <= best rival" if f == best else ""))
        print()
