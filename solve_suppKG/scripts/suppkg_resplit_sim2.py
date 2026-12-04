"""Constrained CUI-pair re-split (keep every node in train when possible), negative-sampling
mass under uniform vs degree^0.75, SAME_CUI edge count, symmetric de-dup share."""
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

D = sys.argv[1]
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, va, te = rd("train"), rd("valid"), rd("test")
al = pd.concat([tr, va, te], ignore_index=True)
cui = lambda x: x.rsplit("_", 1)[0]
SYM = {"COEXISTS_WITH", "INTERACTS_WITH"}

al["g"] = [frozenset((cui(h), cui(t))) for h, t in al[["h", "t"]].itertuples(index=False)]
gnodes = defaultdict(set)
for h, t, g in al[["h", "t", "g"]].itertuples(index=False):
    gnodes[g].update((h, t))
groups = list(gnodes)
nb = Counter()                      # number of bundles touching each node
for g in groups:
    for v in gnodes[g]:
        nb[v] += 1


def evaluate(assign, label):
    s = al.g.map(assign)
    trn, tst = al[s == "train"], al[s == "test"]
    seen = set(trn.h) | set(trn.t)
    deg = Counter(trn.h) + Counter(trn.t)
    uns = (~tst.h.isin(seen) | ~tst.t.isin(seen)).mean()
    md = np.minimum(tst.h.map(lambda x: deg.get(x, 0)), tst.t.map(lambda x: deg.get(x, 0)))
    print(f"  {label:26s} train/valid/test = {(s == 'train').sum()}/{(s == 'valid').sum()}/{len(tst)}  "
          f"unseen-endpoint {uns:.1%}  test min-deg<=2 {(md <= 2).mean():.1%}  "
          f"symmetric share of test {tst.r.isin(SYM).mean():.1%}")


print("== 1. Re-split variants (seed 0)")
rng = np.random.default_rng(0)
order = rng.permutation(len(groups))
u = {groups[i]: x for i, x in zip(order, np.linspace(0, 1, len(groups), endpoint=False))}
evaluate(lambda g: "train" if u[g] < 0.8 else ("valid" if u[g] < 0.9 else "test"), "plain bundle split")
# constrained: walk bundles in random order; send to valid/test only if every node keeps >=1 other bundle in train
left = dict(nb)
target = {"valid": 0.1 * len(al), "test": 0.1 * len(al)}
size = al.groupby("g").size().to_dict()
filled = {"valid": 0, "test": 0}
asg = {}
for i in order:
    g = groups[i]
    dest = "train"
    if all(left[v] >= 2 for v in gnodes[g]):
        for k in ("test", "valid"):
            if filled[k] < target[k] and (filled["test"] <= filled["valid"] or k == "valid"):
                dest = k
                break
    if dest != "train":
        filled[dest] += size[g]
        for v in gnodes[g]:
            left[v] -= 1
    asg[g] = dest
evaluate(lambda g: asg[g], "constrained bundle split")
evaluate(lambda g: "train" if g in set() else None, "dummy") if False else None
orig = pd.concat([tr.assign(s="train"), va.assign(s="valid"), te.assign(s="test")], ignore_index=True)
seen = set(tr.h) | set(tr.t)
deg = Counter(tr.h) + Counter(tr.t)
md = np.minimum(te.h.map(lambda x: deg.get(x, 0)), te.t.map(lambda x: deg.get(x, 0)))
print(f"  {'original split':26s} unseen-endpoint {(~te.h.isin(seen) | ~te.t.isin(seen)).mean():.1%}  "
      f"test min-deg<=2 {(md <= 2).mean():.1%}  symmetric share of test {te.r.isin(SYM).mean():.1%}")

print("\n== 2. Where negative samples land (train degree)")
ents = sorted(set(al.h) | set(al.t))
d = np.array([deg.get(e, 0) for e in ents], float)
q99 = np.quantile(d[d > 0], 0.99)
for name, w in (("uniform", np.ones_like(d)), ("(deg+1)^0.75", (d + 1) ** 0.75), ("50/50 mix", None)):
    if w is None:
        p = 0.5 / len(d) + 0.5 * ((d + 1) ** 0.75) / ((d + 1) ** 0.75).sum()
    else:
        p = w / w.sum()
    print(f"  {name:14s} mass on top-1% hubs (deg>={q99:.0f}) {p[d >= q99].sum():.1%}   on deg<=2 nodes {p[d <= 2].sum():.1%}")
# answers side: degree of true answers in test
ans = pd.concat([te.h, te.t]).map(lambda x: deg.get(x, 0))
print(f"  true test answers: top-1% hubs {(ans >= q99).mean():.1%}, deg<=2 {(ans <= 2).mean():.1%}")

print("\n== 3. SAME_CUI edges")
c = Counter(cui(e) for e in ents)
print(f"  CUIs with >1 node: {sum(1 for k in c.values() if k > 1)}, nodes: {sum(k for k in c.values() if k > 1)}, "
      f"pairs: {sum(k * (k - 1) // 2 for k in c.values() if k > 1)}")

print("\n== 4. Symmetric facts counted twice in train")
s = tr[tr.r.isin(SYM)]
canon = {(min(h, t), r, max(h, t)) for h, r, t in s.itertuples(index=False)}
nd = (~tr.r.isin(SYM)).sum()
print(f"  symmetric rows {len(s)}, unique facts {len(canon)}; symmetric share of positives "
      f"{len(s) / len(tr):.1%} -> {len(canon) / (len(canon) + nd):.1%} after keeping one direction")
