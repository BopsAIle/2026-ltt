"""A3 summary: FL++ vs every baseline on the post-2020 KEGG edge sets (reads out/<set>__typed<t>.npz).

For each set x direction x typed mode: MRR of every model (seed-averaged reciprocal rank), the best
baseline, FL++ - best with a 95% bootstrap CI resampled by QUERY ENTITY, worst FL++ seed minus best
baseline (KLaR at its best seed), W/L vs best, and a Wilcoxon p. dg_dated is also cut at year >= 2019.
usage: FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/summarize_A3.py
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V   # env CS_VARIANT=orig|all|cur

CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
SETS = ["ded_clean", "ded_strict", "dg_strict", "dg_dated", "dg_dated>=2019", "dtg_strict"]
BASES = ["klar", "pop", "cn", "pc", "aa", "nncopy", "ppr", "pprrw"]
DIR = {"ded": ("drug->?disease", "disease->?drug"), "dg": ("disease->?gene", "gene->?disease"),
       "dtg": ("drug->?gene", "gene->?drug")}
rng = np.random.default_rng(0)
rows = []
for name in SETS:
    base = name.split(">=")[0]
    for t in (0, 1, 2):
        d = np.load(f"{V.OUT_A3}/{base}__typed{t}.npz")
        trip = d["triples"]; E = len(trip)
        keep = np.ones(E, bool) if ">=" not in name else d["year"] >= 2019
        seeds = defaultdict(list)
        for k in d.files:
            if k in ("triples", "year"): continue
            seeds[k.split("_s")[0]].append(1.0 / d[k])
        for side in (1, 0):   # 1 = predict tail (head is the query)
            sl = slice(side * E, (side + 1) * E)
            q = (trip[:, 0] if side == 1 else trip[:, 2])[keep]
            RR = {k: np.stack([v[sl][keep] for v in vs]) for k, vs in seeds.items()}   # [seeds, n]
            mean = {k: v.mean(0) for k, v in RR.items()}
            bases = [k for k in BASES if k in mean]   # KLaR may be missing while it is being retrained
            best = max(bases, key=lambda k: mean[k].mean())
            dlt = mean["flpp"] - mean[best]
            groups = defaultdict(list)
            for i, x in enumerate(q): groups[x].append(i)
            G = list(groups.values())
            bs = [dlt[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            worst = RR["flpp"].mean(1).min() - RR[best].mean(1).max()
            try: p = wilcoxon(mean["flpp"], mean[best]).pvalue
            except ValueError: p = np.nan
            rel = base.split("_")[0]
            row = {"set": name, "typed": t, "dir": DIR[rel][0 if side == 1 else 1], "n": int(keep.sum()), "n_q": len(G),
                   **{k: round(float(mean[k].mean()), 4) if k in mean else float("nan") for k in ["flpp"] + BASES},
                   "best_base": best, "d_best": round(float(dlt.mean()), 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                   "d_worstseed": round(float(worst), 4), "W": int((dlt > 1e-12).sum()), "L": int((dlt < -1e-12).sum()), "p_wilcoxon": float(p)}
            for k in ("nncopy", "ppr"):   # FL++ - nncopy / ppr with entity CI, regardless of which baseline is best
                dk = mean["flpp"] - mean[k]
                bk = [dk[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])].mean() for _ in range(2000)]
                row[f"d_{k}"] = round(float(dk.mean()), 4); row[f"ci_{k}"] = "[%+.3f, %+.3f]" % tuple(np.percentile(bk, [2.5, 97.5]))
            rows.append(row)
with open(f"{V.OUT_A3}/A3_summary.csv", "w") as f:
    w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
show = ["set", "typed", "dir", "n", "flpp", "klar", "pop", "pc", "aa", "nncopy", "ppr", "pprrw", "best_base", "d_best", "ci_lo", "ci_hi", "d_worstseed", "W", "L"]
print("\t".join(show))
for r in rows: print("\t".join(str(r[c]) for c in show))
