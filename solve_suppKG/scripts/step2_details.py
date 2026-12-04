"""Bước 2 details: bundle size distribution, per-relation test counts, symmetric de-dup, seed stability."""
import sys
from collections import Counter

import numpy as np
import pandas as pd

D = sys.argv[1]
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, va, te = rd("train"), rd("valid"), rd("test")
al = pd.concat([tr, va, te], ignore_index=True)
cui = lambda x: x.rsplit("_", 1)[0]
SYM = {"COEXISTS_WITH", "INTERACTS_WITH"}
al["g"] = [frozenset((cui(h), cui(t))) for h, t in al[["h", "t"]].itertuples(index=False)]
size = al.groupby("g").size()
print("== bundle sizes")
print(f"  bundles {len(size)}; size=1 {np.mean(size == 1):.1%}, 2 {np.mean(size == 2):.1%}, 3-4 {np.mean((size >= 3) & (size <= 4)):.1%}, >=5 {np.mean(size >= 5):.1%}; max {size.max()}")
print(f"  share of ROWS in bundles with >=2 rows: {size[size >= 2].sum() / len(al):.1%}")
big = size.sort_values(ascending=False).head(3)
for g, n in big.items():
    sub = al[al.g == g]
    print(f"  big bundle {sorted(g)} n={n}: {dict(sub.r.value_counts())}; nodes {sorted(set(sub.h) | set(sub.t))}")
# why rows end up in multi-row bundles
multi = al[al.g.map(size) >= 2]
print(f"  multi-row bundles containing a symmetric relation: {multi[multi.r.isin(SYM)].g.nunique() / multi.g.nunique():.1%}")
nodes_per = al.groupby("g").apply(lambda s: len(set(s.h) | set(s.t)))
print(f"  bundles involving >2 nodes (alias nodes): {np.mean(nodes_per > 2):.1%}")

groups = size.index.to_list()
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    u = {groups[i]: x for i, x in zip(order, np.linspace(0, 1, len(groups), endpoint=False))}
    s = al.g.map(lambda g: "train" if u[g] < 0.8 else ("valid" if u[g] < 0.9 else "test"))
    trn, tst, vl = al[s == "train"], al[s == "test"], al[s == "valid"]
    seen = set(trn.h) | set(trn.t)
    uns = (~tst.h.isin(seen) | ~tst.t.isin(seen)).mean()
    canon = tst[tst.r.isin(SYM)].apply(lambda x: (min(x.h, x.t), x.r, max(x.h, x.t)), axis=1)
    dedup = (~tst.r.isin(SYM)).sum() + canon.nunique()
    print(f"\n== seed {seed}: train/valid/test {len(trn)}/{len(vl)}/{len(tst)}  unseen-endpoint {uns:.1%}  "
          f"test after symmetric de-dup {dedup} (symmetric {canon.nunique()} facts from {len(canon)} rows)")
    if seed == 0:
        c = pd.DataFrame({"train": trn.r.value_counts(), "valid": vl.r.value_counts(), "test": tst.r.value_counts(),
                          "test_original": te.r.value_counts()}).fillna(0).astype(int)
        print(c.sort_values("train", ascending=False).to_string())
