"""Resolve ChEMBL mechanism target ids -> human gene symbols (adds 'target_genes' to each record).
Usage: python -I n1c_chembl_targets.py chembl_candidates.json"""
import sys, json, time, urllib.request
P = sys.argv[1]; d = json.load(open(P)); cache = {}
def tgt(t):
    if t in cache: return cache[t]
    url = f"https://www.ebi.ac.uk/chembl/api/data/target/{t}.json"
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60) as r:
                j = json.load(r); break
        except Exception: time.sleep(3 * (i + 1)); j = {}
    g = set()
    if j.get("organism") == "Homo sapiens":
        for c in j.get("target_components", []):
            for s in c.get("target_component_synonyms", []):
                if s["syn_type"] == "GENE_SYMBOL": g.add(s["component_synonym"])
    cache[t] = sorted(g); time.sleep(0.2); return cache[t]
for k, v in d.items():
    if v.get("found"):
        v["target_genes"] = sorted({g for m in v.get("mechanisms", []) if m.get("target_chembl_id") for g in tgt(m["target_chembl_id"])})
json.dump(d, open(P, "w"), indent=1)
print("records with >=1 human target gene:", sum(bool(v.get("target_genes")) for v in d.values()))
