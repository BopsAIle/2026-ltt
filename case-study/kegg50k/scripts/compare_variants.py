"""Cross-variant table for case study #3 (orig = train-only Nov-28 checkpoints, cur = train-only current code,
all = Kegg50k train+valid+test, current code). typed=1, main cells. FL++ - X with 95% CI (bootstrap by query entity).
usage: FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/compare_variants.py > case-study/kegg50k/out_all/compare_variants.md"""
from collections import defaultdict
import numpy as np

CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
OUT = {"orig": f"{CS}/out", "cur": f"{CS}/out_cur", "all": f"{CS}/out_all"}
CELLS = [("ded_clean", 1, "drug→?disease"), ("ded_clean", 0, "disease→?drug"),
         ("dg_strict", 1, "disease→?gene"), ("dg_strict", 0, "gene→?disease"),
         ("ded_strict", 1, "drug→?disease"), ("ded_strict", 0, "disease→?drug"),
         ("dg_dated>=2019", 1, "disease→?gene"), ("dg_dated>=2019", 0, "gene→?disease")]
BASES = ["klar", "pop", "nncopy", "ppr", "pprrw", "pc", "aa"]
rng = np.random.default_rng(0)


def ci(x, G, B=5000):
    s = np.array([x[g].sum() for g in G]); n = np.array([len(g) for g in G])
    idx = rng.integers(0, len(G), (B, len(G)))
    return np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])


for typed in (1, 0):
    print(f"\n### typed={typed}\n")
    print("| tập | chiều | phiên bản | FL++ | KLaR | Pop | nncopy | PPR | PPR-rw | FL++−KLaR [CI] | FL++−nncopy [CI] | FL++−PPR-rw [CI] | baseline mạnh nhất | FL++−best [CI] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sname, side, dirn in CELLS:
        base = sname.split(">=")[0]
        for v, od in OUT.items():
            d = np.load(f"{od}/{base}__typed{typed}.npz"); t = d["triples"]; E = len(t)
            keep = np.ones(E, bool) if ">=" not in sname else d["year"] >= 2019
            sl = slice(side * E, (side + 1) * E)
            M = {}
            for k in ["flpp"] + BASES:
                ks = [x for x in d.files if x == k or (x.startswith(k + "_s") and x[len(k) + 2:].isdigit())]
                M[k] = np.mean([1 / d[x][sl] for x in ks], 0)[keep]
            q = (t[:, 0] if side == 1 else t[:, 2])[keep]
            g = defaultdict(list)
            for i, x in enumerate(q): g[int(x)].append(i)
            G = [np.array(x) for x in g.values()]
            best = max(BASES, key=lambda k: M[k].mean())
            cells = []
            for b in ("klar", "nncopy", "pprrw", best):
                x = M["flpp"] - M[b]; lo, hi = ci(x, G)
                sig = "**" if lo > 0 or hi < 0 else ""
                cells.append(f"{sig}{x.mean():+.3f}{sig} [{lo:+.3f}, {hi:+.3f}]")
            print(f"| {sname} | {dirn} | {v} | {M['flpp'].mean():.4f} | {M['klar'].mean():.4f} | {M['pop'].mean():.4f} | "
                  f"{M['nncopy'].mean():.4f} | {M['ppr'].mean():.4f} | {M['pprrw'].mean():.4f} | "
                  f"{cells[0]} | {cells[1]} | {cells[2]} | {best} | {cells[3]} |")
