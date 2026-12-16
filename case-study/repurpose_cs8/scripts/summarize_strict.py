"""CS8 strict summary: hit = >=1 interventional CT.gov study with drug in interventions and disease in conditions/title.
P@10 of PrismLink vs base rate (all non-train candidates; disease mode: random 80 of ranks >20) vs popularity top-10.
Also P(random 10 from candidate pool has >= observed hits) via hypergeometric (drug mode, exact pool)."""
import json, collections
from scipy.stats import hypergeom
OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
S = json.load(open(f"{OUT}/strict_cache.json"))
D = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/hetionet_aligned/"
nm = json.load(open(D + "fp_names_rich.json")); deg = collections.Counter()
for l in open(D + "train.tsv"):
    h, r, t = l.rstrip("\n").split("\t")
    if r == "CtD": deg[nm[h]["name"]] += 1; deg[nm[t]["name"]] += 1
hit = lambda d, s: len(S.get(f"{d}||{s}", [])) > 0
rows = [json.loads(l) for l in open(f"{OUT}/pred_drugs_all.jsonl")] + [json.loads(l) for l in open(f"{OUT}/pred_dis_eval.jsonl")]
pop = collections.defaultdict(list)
for l in open(f"{OUT}/pred_dis_pop.jsonl"):
    r = json.loads(l); pop[r["query"]].append(r["candidate"])
by = collections.defaultdict(list)
for r in rows: by[(r["query"], r["mode"])].append(r)
lines = ["| Query | Mode | #cand | PrismLink P@10 | Base rate | Pop P@10 | p (hypergeom, vs random 10) |", "|---|---|---:|---:|---:|---:|---:|"]
for (q, mode), rs in by.items():
    pr = (lambda c: (q, c)) if mode == "drug" else (lambda c: (c, q))
    top = [r["candidate"] for r in rs if r["rank"] <= 10]
    pool = [r["candidate"] for r in rs] if mode == "drug" else [r["candidate"] for r in rs if r["rank"] > 20]
    k = sum(hit(*pr(c)) for c in top); K = sum(hit(*pr(c)) for c in pool)
    popl = sorted([r["candidate"] for r in rs], key=lambda c: -deg[c])[:10] if mode == "drug" else pop[q]
    kp = sum(hit(*pr(c)) for c in popl)
    if mode == "drug":
        p = hypergeom.sf(k - 1, len(pool), K, 10); ps = f"{p:.1e}"
    else:
        from scipy.stats import binom; p = binom.sf(k - 1, 10, K / len(pool)); ps = f"{p:.1e} (binom)"
    lines.append(f"| {q} | {mode} | {rs[0]['n_candidates']} | {k}/10 | {K/len(pool):.2f} | {kp}/10 | {ps} |")
print("\n".join(lines)); open(f"{OUT}/summary_strict.md", "w").write("\n".join(lines) + "\n")
