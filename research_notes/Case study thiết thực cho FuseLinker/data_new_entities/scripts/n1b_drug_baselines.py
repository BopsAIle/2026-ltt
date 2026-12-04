"""Scenario 1 on PrimeKG: new drugs (absent from PrimeKG) -> targets (genes) and indications (diseases).
Ground truth: DrugCentral (dti human genes; omop indication/off-label -> MONDO via UMLS/SNOMED xrefs) for drugs first FDA-approved
>= 2021-07-01; ChEMBL mechanisms (+ phase>=3 indications with MONDO ids) for FDA 2026 approvals.
Baselines (filtered, all PrimeKG genes / diseases as candidates): Pop (train degree in relation) and StemCopy (vote of PrimeKG drugs
that share the drug's USAN/INN stem from ChEMBL). Also reports text-field availability/leak indicators.
Usage: python -I n1b_drug_baselines.py scripts_dir n0_candidates.json chembl_candidates.json"""
import sys, json, re, datetime as dt, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
cand = json.load(open(sys.argv[2])); ch = json.load(open(sys.argv[3]))
pk = primekg_nodes(); dtype = {r["node_index"]: r["node_type"] for r in pk}
pk_gene = {r["node_name"]: r["node_index"] for r in pk if r["node_type"] == "gene/protein"}
pk_drug = {r["node_index"]: r["node_name"].lower() for r in pk if r["node_type"] == "drug"}
pk_mondo = {}
for r in pk:
    if r["node_type"] == "disease":
        for x in r["node_id"].split("_"):
            if x.isdigit(): pk_mondo[int(x)] = r["node_index"]
deg, E = primekg_train()
tg = C.defaultdict(set); ind = C.defaultdict(set); gpop = C.Counter(); dpop = C.Counter()
for h, r, t in E:
    if r == "drug_protein":
        d, g = (h, t) if dtype[h] == "drug" else (t, h); tg[d].add(g); gpop[g] += 1
    elif r == "indication":
        d, s = (h, t) if dtype[h] == "drug" else (t, h); ind[d].add(s); dpop[s] += 1
# MONDO xrefs
x2m = C.defaultdict(set); cur = None
for l in open(MONDO):
    if l.startswith("id: MONDO:"): cur = int(l[10:])
    elif l.startswith("xref: UMLS:"): x2m["UMLS:" + l.split()[1].split(":")[1]].add(cur)
    elif l.startswith("xref: SCTID:"): x2m["SCT:" + l.split()[1].split(":")[1]].add(cur)
# DrugCentral ground truth
name = {r["id"]: r["name"] for r in tsv(f"{DC}/structures.tsv")}; n2s = {norm(v): k for k, v in name.items()}
dti = C.defaultdict(set)
for r in tsv(f"{DC}/dti.tsv"):
    if r["organism"] == "Homo sapiens" and r["gene"]:
        for g in r["gene"].split("|"): dti[r["struct_id"]].add(g)
om = C.defaultdict(set)
for r in tsv(f"{DC}/omop.tsv"):
    if r["relationship_name"] in ("indication", "off-label use"):
        for m in x2m.get("UMLS:" + r["umls_cui"], set()) | x2m.get("SCT:" + r["snomed_conceptid"], set()):
            if m in pk_mondo: om[r["struct_id"]].add(pk_mondo[m])
def stem_sibs(stem):
    if not stem: return set()
    s = stem.strip().lower()
    for part in re.split(r"[,;/ ]+", s):
        pass
    core = s.strip("-")
    if s.startswith("-") and s.endswith("-") : f = lambda n: core in n
    elif s.startswith("-"): f = lambda n: any(w.endswith(core) for w in n.split())
    elif s.endswith("-"): f = lambda n: n.startswith(core)
    else: f = lambda n: core in n
    return {i for i, n in pk_drug.items() if f(n)}
genes = list(pk_gene.values()); dis = sorted(set(pk_mondo.values()))
def rank(score, cands, a, others):
    s = score.get(a, 0); b = t = 0
    for c in cands:
        if c in others or c == a: continue
        v = score.get(c, 0)
        if v > s: b += 1
        elif v == s: t += 1
    return b + 1 + t / 2
def evaluate(label, Q):
    """Q: list of (drug, stem, answer_genes(set idx), answer_dis(set idx))"""
    for kind, cands, pop, sibrel, ai in [("targets", genes, gpop, tg, 2), ("indications", dis, dpop, ind, 3)]:
        rk = C.defaultdict(list); nq = 0; cover = 0; npairs = 0
        for q in Q:
            A = q[ai]
            if not A: continue
            nq += 1; sib = stem_sibs(q[1]); vote = C.Counter()
            for s in sib:
                for g in sibrel[s]: vote[g] += 1
            sc_s = {c: vote[c] + 1e-6 * pop[c] for c in set(vote) | set(pop)}
            for a in A:
                npairs += 1; cover += a in vote
                rk["Pop"].append(rank(pop, cands, a, A)); rk["StemCopy"].append(rank(sc_s, cands, a, A))
        out = [f"{label} {kind}: queries={nq} pairs={npairs} answer-in-stem-siblings={cover}"]
        for nm, r in rk.items():
            n = len(r); out.append(f"{nm} MRR={sum(1/k for k in r)/n:.3f} H@10={sum(k<=10 for k in r)/n:.3f}")
        print("  " + " | ".join(out))
Q_dc = []; Q_fda = []; stats = C.Counter()
for c in cand:
    if c["in_primekg"]: continue
    rec = ch.get(c["name"], {}); stem = rec.get("usan_stem")
    if c["src"] == "DrugCentral":
        s = n2s.get(norm(c["name"]))
        A_g = {pk_gene[g] for g in dti.get(s, ()) if g in pk_gene}; A_d = om.get(s, set())
        Q_dc.append((c["name"], stem, A_g, A_d, rec))
    else:
        A_g = {pk_gene[g] for g in rec.get("target_genes", []) if g in pk_gene}
        A_d = set()
        for i in rec.get("indications", []):
            e = i.get("efo_id") or ""
            if e.startswith("MONDO:") and float(i.get("max_phase_for_ind") or 0) >= 3 and int(e[6:]) in pk_mondo: A_d.add(pk_mondo[int(e[6:])])
        Q_fda.append((c["name"], stem, A_g, A_d, rec))
for lab, Q in [("DrugCentral first-FDA>=2021-07 absent from PrimeKG", Q_dc), ("FDA 2026 novel approvals absent from PrimeKG", Q_fda)]:
    R_ = [q[4] for q in Q]
    print(f"\n== {lab}: n={len(Q)} | ChEMBL found {sum(bool(r.get('found')) for r in R_)} | with usan_stem {sum(bool(r.get('usan_stem')) for r in R_)}"
          f" | with research code {sum(any(t=='RESEARCH_CODE' for _,t in r.get('synonyms',[])) for r in R_)}"
          f" | indication_class set {sum(bool(r.get('indication_class')) for r in R_)}"
          f" | with >=1 PrimeKG target {sum(bool(q[2]) for q in Q)} ({sum(len(q[2]) for q in Q)} pairs)"
          f" | with >=1 PrimeKG indication {sum(bool(q[3]) for q in Q)} ({sum(len(q[3]) for q in Q)} pairs)")
    print("   molecule_type", dict(C.Counter(r.get("molecule_type") for r in R_)))
    print("   usan_year", sorted(C.Counter(r.get("usan_year") for r in R_ if r.get("usan_year")).items()))
    print("   top stems", C.Counter(r.get("usan_stem") for r in R_ if r.get("usan_stem")).most_common(12))
    evaluate(lab, Q)
    for q in Q[:0]: pass
ex = [q for q in Q_fda if q[4].get("usan_stem_definition")][:15]
print("\nFDA2026 stem definitions:", [(q[0], q[4]["usan_stem"], q[4]["usan_stem_definition"]) for q in ex])
