"""supp.ai (AI2, 2021-10 snapshot; CC BY? see notes) agents absent from local suppkg_v1 whose interactions hit local TRAIN nodes.
Usage: python -I n2b_suppai_newnodes.py scripts_dir suppai_dir"""
import sys, json, collections as C, statistics as S
sys.path.insert(0, sys.argv[1]); from common import *
X = sys.argv[2]
LOC = f"{F}/suppkg_v1"; deg = C.Counter(); allloc = set()
for sp in ["train", "valid", "test"]:
    for l in open(f"{LOC}/{sp}.tsv"):
        h, r, t = l.rstrip("\n").split("\t"); allloc |= {h, t}
        if sp == "train": deg[h] += 1; deg[t] += 1
meta = json.load(open(f"{X}/cui_metadata.json")); inter = json.load(open(f"{X}/interaction_id_dict.json"))
sent = json.load(open(f"{X}/sentence_dict.json")); paper = json.load(open(f"{X}/paper_metadata.json"))
print("supp.ai agents", len(meta), C.Counter(v.get("ent_type") for v in meta.values()))
absent = {c for c in meta if c not in allloc}
print("agents absent from local suppkg_v1:", len(absent), C.Counter(meta[c].get("ent_type") for c in absent))
ans = C.defaultdict(dict)
for iid in inter:
    a, b = iid.split("-")[:2]
    for q, o in ((a, b), (b, a)):
        if q in absent and o in deg:
            ss = sent.get(iid, []); yrs = [paper.get(s.get("paper_id"), {}).get("year") for s in ss]
            ans[q][o] = (len(ss), min([y for y in yrs if y] or [None]) if any(yrs) else None)
sup = {q: v for q, v in ans.items() if meta[q].get("ent_type") == "supplement"}
print("absent agents with >=1 interaction to a local train node:", len(ans), "| supplement-typed:", len(sup),
      "pairs", sum(len(v) for v in sup.values()))
print(" supplement pairs with >=2 sentences", sum(1 for v in sup.values() for o, (n, y) in v.items() if n >= 2))
print(" answer degree median", S.median([deg[o] for v in sup.values() for o in v]) if sup else None)
ex = sorted(sup.items(), key=lambda kv: -len(kv[1]))[:12]
for q, v in ex: print("  ex", q, meta[q].get("preferred_name"), len(v), "answers")
print(" sample keys of meta entry", list(next(iter(meta.values())).keys()))
