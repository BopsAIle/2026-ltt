"""A4 summary: pre-registered criteria table from out_A4/*.npz (10k bootstrap by query entity) + A3 reproduction check.
usage: FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/a4_summary.py"""
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V   # env CS_VARIANT=orig|all|cur
CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
SEEDS = [42, 43, 44]
SINGLES = ["flpp", "klar", "pprrw", "ppr", "nncopy", "pop"]
CELLS = [("ded_clean", 1, "drug->?disease", "ded_clean"), ("ded_clean", 0, "disease->?drug", "ded_clean"),
         ("dg_strict", 1, "disease->?gene", "dg_strict"), ("dg_strict", 0, "gene->?disease", "dg_strict"),
         ("ded_strict", 1, "drug->?disease", "ded_strict"), ("ded_strict", 0, "disease->?drug", "ded_strict"),
         ("dg_dated>=2019", 1, "disease->?gene", None), ("dg_dated>=2019", 0, "gene->?disease", None)]
rng = np.random.default_rng(0)
def rr(d, k):
    ks = [x for x in d.files if x == k or (x.startswith(k + "_s") and x[len(k) + 2:].isdigit())]
    return np.mean([1 / d[x] for x in ks], 0)
def ci(x, G, B=10000):
    idx = rng.integers(0, len(G), (B, len(G)))
    sums = np.array([x[g].sum() for g in G]); ns = np.array([len(g) for g in G])
    bs = sums[idx].sum(1) / ns[idx].sum(1)
    return np.percentile(bs, [2.5, 97.5])
print("| tập | chiều | FL++ | best đơn khác | S1 | S1+KLaR | S2 | S2−S1 [CI] | S2−max(đơn) [CI] | S2−(S1+KLaR) [CI] | seed tệ S2−S1 | seed tệ S2−max(đơn) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for sname, side, dirn, a3 in CELLS:
    d = np.load(f"{V.OUT_A4}/{sname}__side{side}.npz"); trip = d["triples"]; E = len(trip)
    if a3 and os.path.exists(f"{V.OUT_A3}/{a3}__typed1.npz"):   # reproduction vs A3 typed=1 npz (absent for v2)
        o = np.load(f"{V.OUT_A3}/{a3}__typed1.npz"); sl = slice(side * E, (side + 1) * E)
        assert (o["triples"] == trip).all()
        for k in ["flpp_s42", "flpp_s43", "flpp_s44", "klar_s42", "klar_s43", "klar_s44", "pprrw", "ppr", "nncopy", "pop"]:
            m = np.mean(np.isclose(o[k][sl], d[k]))
            if m < 0.995: print(f"   !! {sname} side{side} {k} match {m:.4f}")
    qn = trip[:, 0] if side == 1 else trip[:, 2]
    g = defaultdict(list)
    for i, q in enumerate(qn): g[int(q)].append(i)
    G = [np.array(v) for v in g.values()]
    m = {k: rr(d, k).mean() for k in SINGLES + ["S1", "S2", "SK"]}
    d3 = rr(d, "S2") - rr(d, "SK"); c3 = ci(d3, G)
    bo = max([k for k in SINGLES if k != "flpp"], key=m.get)
    bsing = max(SINGLES, key=m.get)
    s2, s1 = rr(d, "S2"), rr(d, "S1")
    d1 = s2 - s1; c1 = ci(d1, G)
    d2 = s2 - rr(d, bsing); c2 = ci(d2, G)
    ws1 = min((1 / d[f"S2_s{s}"] - s1).mean() for s in SEEDS)
    ws2 = min((1 / d[f"S2_s{s}"] - rr(d, bsing)).mean() for s in SEEDS)
    p = wilcoxon(d2[d2 != 0]).pvalue
    print(f"| {sname} | {dirn} | {m['flpp']:.4f} | {bo} {m[bo]:.4f} | {m['S1']:.4f} | {m['SK']:.4f} | **{m['S2']:.4f}** | {d1.mean():+.4f} [{c1[0]:+.4f}, {c1[1]:+.4f}] | vs {bsing}: {d2.mean():+.4f} [{c2[0]:+.4f}, {c2[1]:+.4f}] (Wilcoxon p={p:.1e}) | {d3.mean():+.4f} [{c3[0]:+.4f}, {c3[1]:+.4f}] | {ws1:+.4f} | {ws2:+.4f} |")
