"""Trivial baselines for new-disease -> gene ranking on PrimeKG (filtered, all PrimeKG genes as candidates):
 Pop = train disease_protein degree; PhenoCopy = max Jaccard between the new disease's HPO set (phenotype.hpoa, terms that are
 PrimeKG phenotype nodes) and HPO sets of PrimeKG diseases linked to the gene (train disease_phenotype_positive / disease_protein).
Usage: python -I n3c_baselines.py scripts_dir phenotype.hpoa n3_new_diseases.json"""
import sys, json, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
pk = primekg_nodes()
pk_gene = {r["node_name"]: r["node_index"] for r in pk if r["node_type"] == "gene/protein"}
hpo2idx = {int(r["node_id"]): r["node_index"] for r in pk if r["node_type"] == "effect/phenotype" and r["node_id"].isdigit()}
dtype = {r["node_index"]: r["node_type"] for r in pk}
deg, E = primekg_train()
gdeg = C.Counter(); dis_ph = C.defaultdict(set); gene_dis = C.defaultdict(set)
for h, r, t in E:
    if r == "disease_protein":
        g, d = (h, t) if dtype[h] == "gene/protein" else (t, h); gdeg[g] += 1; gene_dis[g].add(d)
    elif r == "disease_phenotype_positive":
        d, p = (h, t) if dtype[h] == "disease" else (t, h); dis_ph[d].add(p)
x = C.defaultdict(list); cur = None
for l in open(MONDO):
    if l.startswith("id: MONDO:"): cur = int(l[10:])
    elif l.startswith("xref: OMIM:") or l.startswith("xref: Orphanet:"): x[cur].append(l.split()[1].replace("Orphanet:", "ORPHA:"))
hp = C.defaultdict(set)
for l in open(sys.argv[2]):
    if l.startswith("#") or l.startswith("database_id"): continue
    f = l.split("\t")
    if f[2] != "NOT" and f[10] == "P" and int(f[3][3:]) in hpo2idx: hp[f[0]].add(hpo2idx[int(f[3][3:])])
genes = list(pk_gene.values())
res = json.load(open(sys.argv[3]))
sets = {"CLEAN>=2021-07": [r for r in res if not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3 and r["hpo_first"] and r["hpo_first"] >= "2021-07-01"]}
sets["CLEAN>=2023"] = [r for r in sets["CLEAN>=2021-07"] if r["hpo_first"] >= "2023-01-01"]
def rank(score, ans, others):
    s = score[ans]; better = sum(1 for g in genes if g not in others and score[g] > s)
    ties = sum(1 for g in genes if g not in others and g != ans and score[g] == s)
    return better + 1 + ties / 2
for lab, S_ in sets.items():
    out = C.defaultdict(list)
    for r in S_:
        P = set().union(*[hp[i] for i in x[r["mondo"]]]) if x[r["mondo"]] else set()
        sim = {}
        for d, ps in dis_ph.items():
            if ps & P: sim[d] = len(ps & P) / len(ps | P)
        pop = {g: gdeg[g] for g in genes}
        phen = {g: max([sim.get(d, 0) for d in gene_dis[g]] or [0]) + 1e-6 * gdeg[g] for g in genes}
        A = {pk_gene[a] for a in r["ans"]}
        for a in A:
            for nm, sc in [("Pop", pop), ("PhenoCopy", phen)]:
                rk = rank(sc, a, A - {a}); out[nm].append(rk)
    for nm, rks in out.items():
        n = len(rks); print(f"{lab} n_pairs={n} {nm}: MRR={sum(1/k for k in rks)/n:.3f} H@10={sum(k<=10 for k in rks)/n:.3f} H@100={sum(k<=100 for k in rks)/n:.3f} median_rank={sorted(rks)[n//2]:.0f}")
    noprior = sum(1 for r in S_ for a in r["ans"] if gdeg[pk_gene[a]] == 0)
    print(f"   answer genes with NO PrimeKG train disease_protein edge: {noprior} / {sum(len(r['ans']) for r in S_)}")
