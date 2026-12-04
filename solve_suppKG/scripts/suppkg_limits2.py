"""SuppKG limitations, part 2: leak taxonomy (incl. same-CUI alias nodes), hub/low-degree
exposure, clean-subset size, and trivial baselines under FuseLinker's own eval protocol
(20 filtered negatives drawn from test nodes; encoder runs on the test graph)."""
import sys
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

D = sys.argv[1]
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, va, te = rd("train"), rd("valid"), rd("test")
al = pd.concat([tr, va, te], ignore_index=True)
cui = lambda x: x.rsplit("_", 1)[0]
st = lambda x: x.rsplit("_", 1)[-1]
SYM = {"COEXISTS_WITH", "INTERACTS_WITH"}

trT = set(map(tuple, tr[["h", "r", "t"]].values))
trPair = defaultdict(set)          # unordered node pair -> relations
trCuiR = set()                      # (cui_h, r, cui_t) both directions
trCuiPair = set()
for h, r, t in trT:
    trPair[frozenset((h, t))].add(r)
    ch, ct = cui(h), cui(t)
    trCuiR.add((ch, r, ct)); trCuiR.add((ct, r, ch))
    trCuiPair.add(frozenset((ch, ct)))

deg = Counter()
for h, t in tr[["h", "t"]].itertuples(index=False):
    deg[h] += 1; deg[t] += 1
seen = set(deg)


def classify(h, r, t):
    if (t, r, h) in trT:
        return "1 reverse in train"
    if trPair.get(frozenset((h, t)), set()) - {r}:
        return "2 same pair, other rel in train"
    if (cui(h), r, cui(t)) in trCuiR:
        return "3 same CUIs+rel, other semtype node"
    if frozenset((cui(h), cui(t))) in trCuiPair:
        return "4 same CUIs, other rel+semtype"
    if h not in seen or t not in seen:
        return "5 unseen endpoint"
    return "6 clean"


te["cls"] = [classify(*x) for x in te[["h", "r", "t"]].itertuples(index=False)]
te["sym"] = te.r.isin(SYM)
print("== A. Test-triple leak taxonomy (first matching class)")
tab = te.groupby(["cls", "sym"]).size().unstack(fill_value=0)
tab.columns = ["directed", "symmetric"]
tab["total"] = tab.sum(1); tab["%test"] = (tab.total / len(te) * 100).round(1)
print(tab.to_string())
print(f"  multi-node CUIs: {sum(1 for c, n in Counter(map(cui, set(al.h) | set(al.t))).items() if n > 1)}")

print("\n== B. Valid/test pair overlap (same unordered pair in both valid and test)")
vaPair = {frozenset((h, t)) for h, t in va[["h", "t"]].itertuples(index=False)}
print(f"  test triples whose pair is also in valid: {np.mean([frozenset((h, t)) in vaPair for h, t in te[['h', 't']].itertuples(index=False)]):.1%}")

print("\n== C. Degree exposure of test triples (train degree)")
dh = te.h.map(lambda x: deg.get(x, 0)); dt = te.t.map(lambda x: deg.get(x, 0))
q = np.quantile(list(deg.values()), 0.99)
print(f"  top-1% degree threshold: {q:.0f}")
print(f"  test triples touching a top-1% hub: {((dh >= q) | (dt >= q)).mean():.1%}")
print(f"  test triples with min endpoint degree <=2: {(np.minimum(dh, dt) <= 2).mean():.1%}")
mice = {"C0025914_mamm", "C0034693_mamm"}
print(f"  test triples touching mice/rats nodes: {(te.h.isin(mice) | te.t.isin(mice)).mean():.1%}")
for rel in ["TREATS"]:
    s = te[te.r == rel]
    print(f"  test {rel} with organism/population tail: "
          f"{s.t.map(st).isin({'mamm','humn','popg','podg','aggp','anim','vtbt','bact','virs','fngs','plnt','euka','orgm'}).mean():.1%}")

print("\n== D. Clean directed subset per relation (class 6, directed relations)")
cl = te[(te.cls == "6 clean") & ~te.sym]
print(cl.r.value_counts().to_string())
print(f"  total clean directed: {len(cl)} ({len(cl) / len(te):.1%} of test)")

print("\n== E. DC (supplement) test triples")
dc = te[te.h.str.startswith("DC") | te.t.str.startswith("DC")]
print(f"  share of test: {len(dc) / len(te):.1%}; symmetric: {dc.sym.mean():.1%}; "
      f"clean directed: {((dc.cls == '6 clean') & ~dc.sym).sum()}")

# ---------------- FuseLinker protocol baselines ----------------
print("\n== F. Trivial baselines under FuseLinker eval (20 filtered negatives from test nodes, both sides)")
ents = sorted(set(al.h) | set(al.t)); eid = {e: i for i, e in enumerate(ents)}
N = len(ents)
semt = np.array([st(e) for e in ents])
types = sorted(set(semt)); tid = {s: i for i, s in enumerate(types)}
ent_t = np.array([tid[s] for s in semt])
# type prior P(type | r, side) from train
tp_tail = defaultdict(Counter); tp_head = defaultdict(Counter)
for h, r, t in tr[["h", "r", "t"]].itertuples(index=False):
    tp_tail[r][tid[st(t)]] += 1; tp_head[r][tid[st(h)]] += 1
total = set(map(tuple, al[["h", "r", "t"]].values))
test_nodes = sorted(set(te.h) | set(te.t))
# test-graph adjacency (the graph the encoder sees at test time)
adj_test = defaultdict(set)
for h, t in te[["h", "t"]].itertuples(index=False):
    adj_test[h].add(t); adj_test[t].add(h)
rev_tr = defaultdict(set)   # for reverse copy: query (x, r, ?) -> y with (y, r, x) in train
for h, r, t in trT:
    rev_tr[(t, r)].add(h)
rev_tr_h = defaultdict(set)  # query (?, r, x) -> y with (x, r, y) in train
for h, r, t in trT:
    rev_tr_h[(h, r)].add(t)

random.seed(0)
rng = np.random.default_rng(0)
res = defaultdict(list)
res_cls = defaultdict(lambda: defaultdict(list))
for h, r, t, c in te[["h", "r", "t", "cls"]].itertuples(index=False):
    for side in ("tail", "head"):
        q, ans = (h, t) if side == "tail" else (t, h)
        cands = [ans]
        while len(cands) < 21:
            e = random.choice(test_nodes)
            trip = (h, r, e) if side == "tail" else (e, r, t)
            if trip not in total and e not in cands:
                cands.append(e)
        prior = tp_tail[r] if side == "tail" else tp_head[r]
        tprior = np.array([prior.get(tid[st(e)], 0) for e in cands], float)
        tprior = tprior / (tprior.max() + 1e-9)
        rc = rev_tr[(q, r)] if side == "tail" else rev_tr_h[(q, r)]
        revc = np.array([e in rc for e in cands], float)
        nb = np.array([e in adj_test[q] for e in cands], float)
        dg = np.array([deg.get(e, 0) for e in cands], float); dg = dg / (dg.max() + 1)
        noise = rng.random(21) * 1e-6
        for name, sc in (("random", noise),
                         ("degree", dg + noise),
                         ("type prior", tprior + 1e-3 * dg + noise),
                         ("type prior + reverse copy", 10 * revc + tprior + 1e-3 * dg + noise),
                         ("adjacent in test graph", 100 * nb + tprior + noise)):
            rk = 1 + (sc[1:] > sc[0]).sum()
            res[name].append(rk)
            res_cls[name][c].append(rk)
for name, rk in res.items():
    rk = np.array(rk)
    print(f"  {name:28s} MRR {np.mean(1 / rk):.3f}  H@1 {np.mean(rk <= 1):.3f}  H@10 {np.mean(rk <= 10):.3f}")
print("  type prior MRR by leak class:")
for c, rk in sorted(res_cls["type prior"].items()):
    print(f"    {c:40s} {np.mean(1 / np.array(rk)):.3f}  (n={len(rk) // 2})")
