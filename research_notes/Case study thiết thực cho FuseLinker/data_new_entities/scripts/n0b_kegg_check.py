"""Exact Kegg50k membership via current KEGG drug.tsv D-number (name match on the first listed name stem)."""
import sys, json, re
sys.path.insert(0, sys.argv[1]); from common import *
rows = json.load(open(sys.argv[2]))
kg = set(json.load(open(f"{F}/kegg50k/fp_names_rich.json")))
name2D = {}
for l in open(f"{R}/kegg/drug.tsv"):
    D, names = l.rstrip("\n").split("\t", 1)
    for nm in names.split(";"):
        nm = re.sub(r"\s*\(.*?\)\s*", " ", nm).strip()
        name2D.setdefault(norm(nm), set()).add(D)
for r in rows:
    n = norm(r["name"]); Ds = name2D.get(n, set())
    if not Ds:  # salt forms: match on any KEGG name starting with the ingredient
        Ds = {D for k, v in name2D.items() if k.startswith(n + " ") for D in v} if len(n) > 5 else set()
    r["kegg_D"] = sorted(Ds); r["in_kegg50k"] = bool(Ds & kg)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
for src in ["FDA2026", "DrugCentral"]:
    R_ = [r for r in rows if r["src"] == src]
    print(src, "n", len(R_), "has KEGG D", sum(bool(r["kegg_D"]) for r in R_), "in Kegg50k", sum(r["in_kegg50k"] for r in R_),
          "in PrimeKG", sum(r["in_primekg"] for r in R_), "in Het", sum(r["in_het"] for r in R_),
          "absent from all 3", sum(not (r["in_primekg"] or r["in_het"] or r["in_kegg50k"]) for r in R_))
    print("  in Kegg50k:", [r["name"] for r in R_ if r["in_kegg50k"]])
