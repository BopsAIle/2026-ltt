"""S5: DEV gate (PLAN.md §6). Reads ranks/flpp_*.npz and ranks/bl_*.npz, builds the DEV-chosen Ensemble (mean rank of the
3 best baselines on DEV), reports MRR / H@10 / H@100 / H@500, paired bootstrap (by disease) and degree-matched AUROC.
GO  <=> best FL++ variant's DEV MRR >= max baseline DEV MRR  AND  its DEV H@100 >= max baseline DEV H@100.
Usage: python s5_gate.py [dev|test]   (test is run ONCE, after the gate, by S6 — not here)"""
import glob
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
from common5 import *
import cs1_common as C1

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
assert SPLIT == "dev", "TEST is evaluated only by S6 after the gate"
kg = C1.get_kg()
e2i = {e: i for i, e in enumerate(kg.ent)}
Q = load_queries()
NQ = len(Q)
genes = np.array([i for i, t in enumerate(kg.types) if t == "Gene"])
G = len(genes)
gpos = {g: j for j, g in enumerate(genes)}
ANS = [[gpos[e2i[a]] for a in r["ans"]] for r in Q]
tr = kg.train_data
dp = tr[tr[:, 1] == kg.rel_names.index("disease_protein")]
gd = np.bincount(dp[:, 0], minlength=kg.num_nodes)[genes]
KEY2 = gd * 1e5 + kg.train_degree[genes]
sel = np.array([r["split"] == SPLIT for r in Q])
pairs_q = np.array([qi for qi in range(NQ) for _ in ANS[qi]])
pairs_a = np.array([a for qi in range(NQ) for a in ANS[qi]])
psel = sel[pairs_q]


def positions(S):
    """pos[q, g] = 0-based position of gene g in the popularity-tie-broken ranking of query q."""
    P = np.empty(S.shape, np.int32)
    for qi in range(S.shape[0]):
        o = np.lexsort((-KEY2, -S[qi]))
        P[qi, o] = np.arange(G)
    return P


def filt_rank(P):
    """filtered rank (1-based) of each pair from positions (other answers of the query removed)."""
    out = np.empty(len(pairs_q))
    for k, (qi, a) in enumerate(zip(pairs_q, pairs_a)):
        out[k] = 1 + P[qi, a] - sum(P[qi, b] < P[qi, a] for b in ANS[qi] if b != a)
    return out


M = {}
for f in sorted(glob.glob(f"{RANKS}/flpp_*.npz")) + sorted(glob.glob(f"{RANKS}/bl_*.npz")):
    z = np.load(f)
    name = f.rsplit("/", 1)[1][:-4].replace("bl_", "")
    S = z["scores"].astype(np.float64)
    assert np.array_equal(z["genes"], genes)
    P = positions(S)
    M[name] = {"P": P, "rank": z["rank"].astype(np.float64), "cfg": str(z["config"]) if "config" in z else ""}
    r2 = filt_rank(P)
    if name.startswith("flpp") or name == "text":
        assert np.allclose(np.sort(r2[psel]), np.sort(M[name]["rank"][sel[z["q"]]]), atol=1.0), name
    M[name]["rank"] = r2


def metr(r):
    return {"MRR": np.mean(1 / r), "H@10": np.mean(r <= 10), "H@100": np.mean(r <= 100), "H@500": np.mean(r <= 500), "med": np.median(r)}


base = [n for n in M if not n.startswith("flpp")]
dev_mrr = {n: metr(M[n]["rank"][psel])["MRR"] for n in base}
top3 = sorted(base, key=lambda n: -dev_mrr[n])[:3]
Pens = positions(-np.mean([M[n]["P"] for n in top3], 0).astype(np.float64))
M["ensemble"] = {"P": Pens, "rank": filt_rank(Pens), "cfg": "+".join(top3)}
base.append("ensemble")
flpp = [n for n in M if n.startswith("flpp")]

# degree-matched negatives (shared across methods)
rng = np.random.RandomState(0)
binof = np.minimum(np.floor(np.log2(gd + 1)).astype(int), 8)
bins = {b: np.where(binof == b)[0] for b in np.unique(binof)}
NEG = []
for qi, a in zip(pairs_q, pairs_a):
    cand = bins[binof[a]]
    cand = cand[~np.isin(cand, ANS[qi])]
    NEG.append(rng.choice(cand, 10, replace=len(cand) < 10))
NEG = np.array(NEG)


def auroc_vec(P):
    return np.array([np.mean(P[qi, n] > P[qi, a]) for qi, a, n in zip(pairs_q, pairs_a, NEG)])


B = 2000
idx = np.where(psel)[0]
BS = np.random.RandomState(42).randint(0, len(idx), (B, len(idx)))


def ci(v):
    s = v[idx][BS].mean(1)
    return np.percentile(s, [2.5, 97.5])


rows = []
for n in flpp + base:
    r = M[n]["rank"]
    m = metr(r[psel])
    au = auroc_vec(M[n]["P"])
    M[n]["au"] = au
    rows.append((n, m, au[psel].mean(), ci(au)))
rows.sort(key=lambda x: -x[1]["MRR"])
bestF = max(flpp, key=lambda n: metr(M[n]["rank"][psel])["MRR"])
mF = metr(M[bestF]["rank"][psel])
bmrr = max(base, key=lambda n: metr(M[n]["rank"][psel])["MRR"])
bh100 = max(base, key=lambda n: metr(M[n]["rank"][psel])["H@100"])
go = mF["MRR"] >= metr(M[bmrr]["rank"][psel])["MRR"] and mF["H@100"] >= metr(M[bh100]["rank"][psel])["H@100"]

L = [f"# S5 — DEV gate ({psel.sum()} pairs / {sel.sum()} diseases)", "",
     f"Ensemble = mean position of {', '.join(top3)} (top-3 baselines by DEV MRR).", "",
     "| method | MRR | H@10 | H@100 | H@500 | median rank | deg-matched AUROC [95% CI] |", "|---|---|---|---|---|---|---|"]
for n, m, a, c in rows:
    b = "**" if n == bestF else ""
    L.append(f"| {b}{n}{b} | {m['MRR']:.4f} | {m['H@10']:.3f} | {m['H@100']:.3f} | {m['H@500']:.3f} | {m['med']:.0f} | {a:.3f} [{c[0]:.3f}, {c[1]:.3f}] |")
L += ["", f"## Paired bootstrap on DEV: {bestF} minus baseline (2,000 resamples by disease)", "",
      "| baseline | ΔMRR [95% CI] | ΔH@100 [95% CI] | ΔAUROC [95% CI] |", "|---|---|---|---|"]
rF = M[bestF]["rank"]
for n in sorted(base, key=lambda n: -metr(M[n]["rank"][psel])["MRR"]):
    rB = M[n]["rank"]
    d1 = 1 / rF - 1 / rB
    d2 = (rF <= 100).astype(float) - (rB <= 100)
    d3 = M[bestF]["au"] - M[n]["au"]
    L.append(f"| {n} | {d1[idx].mean():+.4f} [{ci(d1)[0]:+.4f}, {ci(d1)[1]:+.4f}] | {d2[idx].mean():+.3f} [{ci(d2)[0]:+.3f}, {ci(d2)[1]:+.3f}] | "
             f"{d3[idx].mean():+.3f} [{ci(d3)[0]:+.3f}, {ci(d3)[1]:+.3f}] |")
L += ["", "## Gate", "",
      f"- best FL++ variant on DEV: **{bestF}** (MRR {mF['MRR']:.4f}, H@100 {mF['H@100']:.3f})",
      f"- strongest baseline by MRR: **{bmrr}** ({metr(M[bmrr]['rank'][psel])['MRR']:.4f}); by H@100: **{bh100}** ({metr(M[bh100]['rank'][psel])['H@100']:.3f})",
      f"- **decision: {'GO' if go else 'NO-GO'}**",
      "", "Configurations: " + "; ".join(f"{n}={M[n]['cfg']}" for n in base if M[n]['cfg'])]
open(f"{OUT}/dev_gate.md", "w").write("\n".join(L) + "\n")
json.dump({"bestF": bestF, "best_baseline_mrr": bmrr, "best_baseline_h100": bh100, "ensemble": top3, "go": bool(go)},
          open(f"{OUT}/dev_gate.json", "w"), indent=1)
print("\n".join(L))
