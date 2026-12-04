"""Scenario 2: nodes in SuppKG v2 (2024 edgelist) absent from SuppKG v1 / local suppkg_v1, whose v2 edges hit local TRAIN nodes.
Usage: python -I n2_suppkg_v2_newnodes.py scripts_dir out.json"""
import sys, json, ast, collections as C, statistics as S
sys.path.insert(0, sys.argv[1]); from common import *
LOC = f"{F}/suppkg_v1"; V1 = f"{R}/suppkg_v1/supp_kg.json"
deg = C.Counter(); allloc = set(); RELS = set()
for sp in ["train", "valid", "test"]:
    for l in open(f"{LOC}/{sp}.tsv"):
        h, r, t = l.rstrip("\n").split("\t"); allloc |= {h, t}; RELS.add(r)
        if sp == "train": deg[h] += 1; deg[t] += 1
d = json.load(open(V1)); v1nodes = {n["id"] for n in d["nodes"]}; del d
names = json.load(open(f"{LOC}/fp_names.json")) if False else None
E = C.defaultdict(lambda: C.defaultdict(set))   # newnode -> (rel, dir, other) -> sentences
for l in open(SUPPV2):
    h, t, rest = l.split(" ", 2)
    hn, tn = h not in v1nodes and h not in allloc, t not in v1nodes and t not in allloc
    if hn == tn: continue
    for r, s in ast.literal_eval(rest.strip()).items():
        if r not in RELS: continue
        if hn and t in deg: E[h][(r, "out", t)].add(s.strip())
        if tn and h in deg: E[t][(r, "in", h)].add(s.strip())
print("v2 new nodes (not in v1 nor local) with >=1 edge (local preds) to a local TRAIN node:", len(E))
kind = C.Counter("DC (iDISK)" if n.startswith("DC") else "UMLS CUI" for n in E); print(" by id type", kind)
pairs = sum(len({(k[0], k[1], k[2]) for k in v}) for v in E.values()); print(" (node,rel,dir,answer) answer pairs", pairs)
ge2 = {n: v for n, v in E.items() if len({k[2] for k in v}) >= 2}
print(" nodes with >=2 distinct answer nodes", len(ge2))
sup2 = {n: [k for k, s in v.items() if len(s) >= 2] for n, v in E.items()}; sup2 = {n: v for n, v in sup2.items() if v}
print(" nodes with >=1 answer supported by >=2 sentences", len(sup2), "pairs", sum(len(v) for v in sup2.values()))
dc = {n: v for n, v in E.items() if n.startswith("DC")}
print(" DC nodes", len(dc), "pairs", sum(len(v) for v in dc.values()), "rel mix", C.Counter(k[0] for v in dc.values() for k in v).most_common(8))
print(" answer train degree median", S.median([deg[k[2]] for v in E.values() for k in v]))
print(" all-node rel mix", C.Counter(k[0] for v in E.values() for k in v).most_common(10))
json.dump({n: sorted([list(k) + [len(s)] for k, s in v.items()]) for n, v in E.items()}, open(sys.argv[2], "w"))
top = sorted(E.items(), key=lambda kv: -len(kv[1]))[:15]
for n, v in top: print("  ex", n, len(v), sorted({k[0] for k in v})[:5], next(iter(next(iter(v.values()))))[:140])
