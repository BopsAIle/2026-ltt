"""Date proxy for 'new' diseases: earliest HPO biocuration date of the disease's OMIM/ORPHA xref (phenotype.hpoa).
Usage: python -I n3b_hpo_dates.py scripts_dir phenotype.hpoa n3_new_diseases.json"""
import sys, json, re, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
first = {}
for l in open(sys.argv[2]):
    if l.startswith("#") or l.startswith("database_id"): continue
    f = l.rstrip("\n").split("\t")
    for d in re.findall(r"\[(\d{4}-\d{2}-\d{2})\]", f[11]):
        if f[0] not in first or d < first[f[0]]: first[f[0]] = d
x = C.defaultdict(list); cur = None
for l in open(MONDO):
    if l.startswith("id: MONDO:"): cur = int(l[10:])
    elif l.startswith("xref: OMIM:") or l.startswith("xref: Orphanet:"):
        x[cur].append(l.split()[1].replace("Orphanet:", "ORPHA:"))
res = json.load(open(sys.argv[3]))
clean = [r for r in res if not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3]
for r in res:
    ds = [first[i] for i in x[r["mondo"]] if i in first]; r["hpo_first"] = min(ds) if ds else None
json.dump(res, open(sys.argv[3], "w"), indent=0)
for lab, S_ in [("all", res), ("CLEAN", clean)]:
    c = C.Counter((r["hpo_first"] or "none")[:4] for r in S_)
    post = [r for r in S_ if r["hpo_first"] and r["hpo_first"] >= "2021-07-01"]
    print(lab, len(S_), "earliest HPO annotation year", sorted(c.items()), "| >=2021-07-01:", len(post), "diseases", sum(r["n_ans"] for r in post), "pairs")
    post23 = [r for r in S_ if r["hpo_first"] and r["hpo_first"] >= "2023-01-01"]
    print("   >=2023-01-01:", len(post23), "diseases", sum(r["n_ans"] for r in post23), "pairs")
