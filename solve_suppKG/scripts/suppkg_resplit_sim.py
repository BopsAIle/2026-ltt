"""Simulate the proposals: (1) relation shares under sqrt-balanced sampling,
(2) a CUI-pair grouped 80/10/10 re-split and its leak/unseen numbers,
(3) size of the TREATS->organism subset per split."""
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

D = sys.argv[1]
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, va, te = rd("train"), rd("valid"), rd("test")
al = pd.concat([tr.assign(s="train"), va.assign(s="valid"), te.assign(s="test")], ignore_index=True)
cui = lambda x: x.rsplit("_", 1)[0]
st = lambda x: x.rsplit("_", 1)[-1]

print("== 1. Relation share in train: uniform edge sampling vs p(r) ~ sqrt(n_r)")
n = tr.r.value_counts()
sq = np.sqrt(n) / np.sqrt(n).sum()
print(pd.DataFrame({"n": n, "uniform%": (n / n.sum() * 100).round(2), "sqrt%": (sq * 100).round(2)}).to_string())

print("\n== 2. Re-split grouped by unordered CUI pair (seed 0)")
al["g"] = [frozenset((cui(h), cui(t))) for h, t in al[["h", "t"]].itertuples(index=False)]
groups = al.g.unique()
print(f"  groups: {len(groups)}  (triples {len(al)})")
rng = np.random.default_rng(0)
u = dict(zip(groups, rng.random(len(groups))))
al["s2"] = al.g.map(lambda g: "train" if u[g] < 0.8 else ("valid" if u[g] < 0.9 else "test"))
for name, col in (("original", "s"), ("CUI-pair re-split", "s2")):
    trn = al[al[col] == "train"]; tst = al[al[col] == "test"]
    trT = set(map(tuple, trn[["h", "r", "t"]].values))
    trP = {frozenset((h, t)) for h, t in trn[["h", "t"]].itertuples(index=False)}
    trC = set(trn.g)
    seen = set(trn.h) | set(trn.t)
    rev = np.mean([(t, r, h) in trT for h, r, t in tst[["h", "r", "t"]].itertuples(index=False)])
    pair = np.mean([frozenset((h, t)) in trP for h, t in tst[["h", "t"]].itertuples(index=False)])
    cp = tst.g.isin(trC).mean()
    uns = (~tst.h.isin(seen) | ~tst.t.isin(seen)).mean()
    print(f"  {name:18s} test={len(tst):6d}  reverse-in-train {rev:.1%}  same-node-pair {pair:.1%}  "
          f"same-CUI-pair {cp:.1%}  unseen-endpoint {uns:.1%}  nodes-only-in-valid/test "
          f"{len((set(al.h) | set(al.t)) - seen)}")

print("\n== 3. TREATS with organism/population tail, per split")
org = {"mamm", "humn", "popg", "podg", "aggp", "anim", "vtbt", "bact", "virs", "fngs", "plnt", "euka", "orgm"}
m = (al.r == "TREATS") & al.t.map(st).isin(org)
print(al[m].groupby("s").size().to_string())
print("  top tail types:", dict(al[m].t.map(st).value_counts().head(6)))
