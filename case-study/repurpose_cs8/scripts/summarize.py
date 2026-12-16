"""CS8 summary: for each query, CT.gov hit-rate in PrismLink top-10 vs. base rate over all non-train candidates
(drug mode) or a random sample of 80 (disease mode), and vs. a popularity ranking (train CtD degree of the candidate).
A 'CT hit' = at least one ClinicalTrials.gov study listing the drug as intervention and the disease as condition."""
import json, collections, random, sys
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/scripts")
OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
cache = json.load(open(f"{OUT}/evidence_cache.json"))
D = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/hetionet_aligned/"
nm = json.load(open(D + "fp_names_rich.json"))
deg = collections.Counter()
for l in open(D + "train.tsv"):
    h, r, t = l.rstrip("\n").split("\t")
    if r == "CtD": deg[nm[h]["name"]] += 1; deg[nm[t]["name"]] += 1

def ev(drug, dis):
    return cache.get(f"{drug}||{dis}")

def hit(e): return e is not None and e["ct_n"] > 0

rows = [json.loads(l) for l in open(f"{OUT}/pred_drugs_all.jsonl")] + [json.loads(l) for l in open(f"{OUT}/pred_dis_eval.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[(r["query"], r["mode"])].append(r)
print(f"{'query':30s} mode     n_cand  PL@10  base   pop@10(looked-up)  held-out ranks")
for (q, mode), rs in by.items():
    pair = (lambda r: (q, r["candidate"])) if mode == "drug" else (lambda r: (r["candidate"], q))
    top = [r for r in rs if r["rank"] <= 10]
    rest = [r for r in rs if r["rank"] > 10] if mode == "disease" else rs  # disease: random sample excl. top20? see below
    if mode == "disease": rest = [r for r in rs if r["rank"] > 20]
    pl = sum(hit(ev(*pair(r))) for r in top) / len(top)
    base = sum(hit(ev(*pair(r))) for r in rest) / max(1, len(rest))
    pop = sorted(rs, key=lambda r: -deg[r["candidate"]])[:10]
    known = [ev(*pair(r)) for r in pop]
    pp = sum(hit(e) for e in known) / 10 if all(e is not None for e in known) else float("nan")
    ho = [(r["rank"], r["candidate"]) for r in rs if r["status"].startswith("held")]
    print(f"{q[:30]:30s} {mode:8s} {rs[0]['n_candidates']:6d}  {pl:.2f}  {base:.2f}  {pp:.2f}  {ho}")
