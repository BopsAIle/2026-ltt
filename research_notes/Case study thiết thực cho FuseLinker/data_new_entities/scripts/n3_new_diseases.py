"""Scenario 3: diseases absent from PrimeKG (MONDO, current release) with GenCC gene–disease curations whose genes ARE
PrimeKG gene nodes. Measures counts, dates, name/definition leakage, parent-copy shortcut and HPO phenotype availability.
Usage: python -I n3_new_diseases.py scripts_dir gencc.tsv phenotype.hpoa out.json"""
import sys, json, re, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
GENCC, HPOA, OUT = sys.argv[2:5]
GOOD = {"Definitive", "Strong", "Moderate"}
pk = primekg_nodes()
pk_mondo = {}  # mondo int -> node_index
for r in pk:
    if r["node_type"] == "disease":
        for x in r["node_id"].split("_"):
            if x.isdigit(): pk_mondo[int(x)] = r["node_index"]
pk_gene = {r["node_name"]: r["node_index"] for r in pk if r["node_type"] == "gene/protein"}
pk_pheno = {int(r["node_id"]): r["node_name"] for r in pk if r["node_type"] == "effect/phenotype" and r["node_id"].isdigit()}
deg, E = primekg_train()
dis_genes = C.defaultdict(set)   # PrimeKG disease node_index -> gene node_index (train disease_protein)
for h, r, t in E:
    if r == "disease_protein":
        dis_genes[h].add(t); dis_genes[t].add(h)
# MONDO
T = {}; cur = None
for l in open(MONDO):
    l = l.rstrip("\n")
    if l == "[Term]": cur = {"name": "", "def": "", "syn": [], "isa": [], "obs": False, "xref": []}; continue
    if l.startswith("[Typedef]"): cur = None; continue
    if cur is None: continue
    if l.startswith("id: MONDO:"): T[int(l[10:])] = cur
    elif l.startswith("name: "): cur["name"] = l[6:]
    elif l.startswith("def: "): cur["def"] = l[5:].split('" [')[0].strip('"')
    elif l.startswith("synonym: "): cur["syn"].append(l.split('"')[1])
    elif l.startswith("is_a: MONDO:"): cur["isa"].append(int(l.split()[1][6:]))
    elif l.startswith("is_obsolete: true"): cur["obs"] = True
    elif l.startswith("xref: "): cur["xref"].append(l.split()[1])
live = {k for k, v in T.items() if not v["obs"]}
print("MONDO live terms", len(live), "| PrimeKG MONDO ids", len(pk_mondo), "| live MONDO absent from PrimeKG", len(live - set(pk_mondo)))
def pk_anc(m, seen=None):
    """nearest PrimeKG ancestors"""
    out = set(); stack = list(T.get(m, {}).get("isa", [])); seen = set()
    while stack:
        p = stack.pop()
        if p in seen: continue
        seen.add(p)
        if p in pk_mondo: out.add(pk_mondo[p])
        else: stack.extend(T.get(p, {}).get("isa", []))
    return out
# GenCC
G = C.defaultdict(lambda: C.defaultdict(list))
for r in tsv(GENCC):
    if r["classification_title"] not in GOOD: continue
    m = int(r["disease_curie"].split(":")[1]); G[m][r["gene_symbol"]].append(r)
# HPO phenotypes per OMIM/ORPHA id
hp = C.defaultdict(set)
for l in open(HPOA):
    if l.startswith("#") or l.startswith("database_id"): continue
    f = l.split("\t")
    if f[2] != "NOT" and f[10] == "P": hp[f[0]].add(int(f[3].split(":")[1]))
res = []; stats = C.Counter()
for m, genes in G.items():
    if m in pk_mondo or m not in T or T[m]["obs"]: continue
    stats["gencc_disease_absent_from_primekg"] += 1
    ans = {g for g in genes if g in pk_gene}
    if not ans: stats["no_answer_gene_in_primekg"] += 1; continue
    first = min(x["submitted_as_date"][:10] for g in ans for x in genes[g])
    t = T[m]; text = " ".join([t["name"], t["def"]] + t["syn"])
    name_leak = any(re.search(r"\b" + re.escape(g) + r"\b", t["name"] + " " + " ".join(t["syn"])) for g in ans)
    def_leak = any(re.search(r"\b" + re.escape(g) + r"\b", t["def"]) for g in ans)
    anc = pk_anc(m); par_genes = set().union(*[dis_genes[a] for a in anc]) if anc else set()
    ansidx = {pk_gene[g] for g in ans}
    ids = [x for x in t["xref"] if x.startswith(("OMIM:", "Orphanet:"))]
    phen = set()
    for x in ids: phen |= hp.get(x.replace("Orphanet:", "ORPHA:"), set())
    res.append(dict(mondo=m, name=t["name"], has_def=bool(t["def"]), n_ans=len(ans), ans=sorted(ans), first_gencc=first,
                    name_leak=name_leak, def_leak=def_leak, n_pk_anc=len(anc), parent_hit=len(ansidx & par_genes),
                    parent_genes=len(par_genes), n_hpo=len(phen), n_hpo_in_pk=len(phen & set(pk_pheno)),
                    ans_deg=[deg[pk_gene[g]] for g in ans]))
json.dump(res, open(OUT, "w"), indent=0)
print(dict(stats))
n = len(res); P = sum(r["n_ans"] for r in res)
print("new diseases with >=1 PrimeKG answer gene (Def/Strong/Mod):", n, "pairs", P)
for lab, f in [("name/synonym states answer gene", lambda r: r["name_leak"]), ("definition states answer gene", lambda r: r["def_leak"]),
               ("name OR def leak", lambda r: r["name_leak"] or r["def_leak"]), ("has definition", lambda r: r["has_def"]),
               ("has >=3 HPO phenotypes", lambda r: r["n_hpo"] >= 3), ("has PrimeKG ancestor", lambda r: r["n_pk_anc"] > 0),
               ("first GenCC curation >= 2021-07-01", lambda r: r["first_gencc"] >= "2021-07-01"),
               ("CLEAN: no name/def leak AND >=3 HPO", lambda r: not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3)]:
    s = [r for r in res if f(r)]; print(f"  {lab}: {len(s)} diseases, {sum(r['n_ans'] for r in s)} pairs")
clean = [r for r in res if not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3]
hit = sum(r["parent_hit"] for r in clean); tot = sum(r["n_ans"] for r in clean)
print("  parent-copy shortcut (CLEAN): answer pairs already linked to a PrimeKG ancestor disease:", hit, "/", tot)
import statistics as S
print("  answer gene train degree median (CLEAN):", S.median([d for r in clean for d in r["ans_deg"]]))
print("  median parent gene-set size (CLEAN, with ancestor):", S.median([r["parent_genes"] for r in clean if r["n_pk_anc"]]))
by = C.Counter(r["first_gencc"][:4] for r in clean); print("  CLEAN by first GenCC year:", sorted(by.items()))
for r in clean[:12]: print("   ex", r["mondo"], r["name"], r["ans"], "nHPO", r["n_hpo"], "parent_hit", r["parent_hit"])
