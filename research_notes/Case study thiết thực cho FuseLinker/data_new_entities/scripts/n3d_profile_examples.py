"""Print example non-leaky disease profiles (MONDO name + definition + HPO phenotype names) for new diseases.
Usage: python -I n3d_profile_examples.py scripts_dir phenotype.hpoa n3_new_diseases.json"""
import sys, json, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
pk = primekg_nodes(); hname = {int(r["node_id"]): r["node_name"] for r in pk if r["node_type"] == "effect/phenotype" and r["node_id"].isdigit()}
T = {}; cur = None
for l in open(MONDO):
    l = l.rstrip("\n")
    if l.startswith("id: MONDO:"): cur = int(l[10:]); T[cur] = {"x": [], "def": ""}
    elif cur is not None and l.startswith("def: "): T[cur]["def"] = l[5:].split('" [')[0].strip('"')
    elif cur is not None and (l.startswith("xref: OMIM:") or l.startswith("xref: Orphanet:")): T[cur]["x"].append(l.split()[1].replace("Orphanet:", "ORPHA:"))
hp = C.defaultdict(list)
for l in open(sys.argv[2]):
    if l.startswith("#") or l.startswith("database_id"): continue
    f = l.split("\t")
    if f[2] != "NOT" and f[10] == "P": hp[f[0]].append(int(f[3][3:]))
res = json.load(open(sys.argv[3]))
clean = [r for r in res if not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3 and (r.get("hpo_first") or "") >= "2023-01-01"]
for r in clean[:: max(1, len(clean)//5)][:5]:
    ph = [hname.get(h, f"HP:{h}") for i in T[r["mondo"]]["x"] for h in hp.get(i, [])][:10]
    print(f"MONDO:{r['mondo']:07d} | {r['name']} | def: {T[r['mondo']]['def'][:160]!r} | HPO(first 10): {'; '.join(ph)} | answer: {r['ans']} | HPO first: {r['hpo_first']}")
