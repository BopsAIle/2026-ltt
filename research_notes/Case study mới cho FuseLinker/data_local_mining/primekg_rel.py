"""PrimeKG per relation x direction on the c4 50k test subset (and c1 part), from case-study/primekg/ranks."""
import sys, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
kg = C.get_kg(); te = kg.test_data
R = C.RANKS
q = np.load(f"{R}/_queries.npz"); tidx, side, Q = q["tidx"], q["side"], q["Q"]
sub = np.isin(tidx, kg.test_sub_idx)
M = {k: np.load(f"{R}/{k}.npz")["full"] for k in ("flpp_pubmedbert", "klar_pubmedbert", "pop", "text_pubmedbert", "klarnn_pubmedbert")}
for k in M: assert np.array_equal(np.load(f"{R}/{k}.npz")["tidx"], tidx)
rr = {k: 1 / v for k, v in M.items()}
seen = kg.seen; h, r, t = te[tidx, 0], te[tidx, 1], te[tidx, 2]
c1 = seen[h] & seen[t]
rng = np.random.default_rng(0)
def ci(d):
    i = rng.integers(0, len(d), (1000, len(d))); m = d[i].mean(1); return np.percentile(m, [2.5, 97.5])
print("rel\tside\tn\tFL++\tKLaR\tPop\ttext\tKLaR+NN\tH10_FL\tH10_pop\tdFL-Pop\tci\tW/L pop\tW/L klar")
rows = []
for rel in range(kg.num_rels):
    for sd in (0, 1):
        m = sub & (r == rel) & (side == sd)
        if m.sum() < 100: continue
        d = rr["flpp_pubmedbert"][m] - np.maximum(rr["pop"][m], rr["klar_pubmedbert"][m] * 0 + rr["pop"][m])
        lo, hi = ci(rr["flpp_pubmedbert"][m] - rr["pop"][m])
        w = lambda a, b: f"{int((rr[a][m] > rr[b][m]).sum())}/{int((rr[a][m] < rr[b][m]).sum())}"
        rows.append((kg.rel_names[rel], "head?" if sd == 0 else "tail?", int(m.sum()), *(rr[k][m].mean() for k in M),
                     (M["flpp_pubmedbert"][m] <= 10).mean(), (M["pop"][m] <= 10).mean(),
                     rr["flpp_pubmedbert"][m].mean() - rr["pop"][m].mean(), f"[{lo:.3f},{hi:.3f}]",
                     w("flpp_pubmedbert", "pop"), w("flpp_pubmedbert", "klar_pubmedbert")))
for x in sorted(rows, key=lambda x: -x[10]):
    print("\t".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in x))
m = sub
print("ALL subset", m.sum(), {k: round(rr[k][m].mean(), 4) for k in rr})
