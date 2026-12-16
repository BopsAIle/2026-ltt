"""CS8 final summary: strict CT.gov P@10 for PrismLink seeds 42/43/44, Pop, AA, PPR-rw; base rate; top-10 overlap
across seeds; held-out ranks per seed. Writes out/summary_final.md and out/summary_final.json."""
import json, collections
from scipy.stats import hypergeom, binom
OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
S = json.load(open(f"{OUT}/strict_cache.json"))
D = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/hetionet_aligned/"
nm = json.load(open(D + "fp_names_rich.json")); deg = collections.Counter()
for l in open(D + "train.tsv"):
    h, r, t = l.rstrip("\n").split("\t")
    if r == "CtD": deg[nm[h]["name"]] += 1; deg[nm[t]["name"]] += 1
hit = lambda d, s: len(S.get(f"{d}||{s}", [])) > 0
L = lambda f: [json.loads(l) for l in open(f"{OUT}/{f}")]
full = L("pred_drugs_all.jsonl") + L("pred_dis_eval.jsonl")          # seed 42, base-rate pools
seed = {42: L("pred_drugs_all.jsonl") + L("pred_ad_all.jsonl"), 43: L("pred_s43.jsonl"), 44: L("pred_s44.jsonl")}
popd = collections.defaultdict(list)
for r in L("pred_dis_pop.jsonl"): popd[r["query"]].append(r["candidate"])
base = {m: collections.defaultdict(list) for m in ("AA", "PPR-rw")}
for m in base:
    for r in L(f"pred_base_{m}.jsonl"): base[m][r["query"]].append(r["candidate"])
order = ["Sorafenib", "Imatinib", "Thalidomide", "Sildenafil", "Sirolimus", "Metformin", "Atorvastatin", "Valproic Acid",
         "Alzheimer's disease", "multiple sclerosis"]
res, lines = {}, ["| Query | #cand | PL s42 | s43 | s44 | top-10 overlap 42∩43, 42∩44 | base | Pop | AA | PPR-rw | p (s42) | held-out ranks s42/43/44 |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|"]
for q in order:
    rs = [r for r in full if r["query"] == q]; mode = rs[0]["mode"]
    pr = (lambda c: (q, c)) if mode == "drug" else (lambda c: (c, q))
    tops = {sd: [r["candidate"] for r in seed[sd] if r["query"] == q and r["rank"] <= 10] for sd in seed}
    k = {sd: sum(hit(*pr(c)) for c in tops[sd]) for sd in tops}
    pool = [r["candidate"] for r in rs] if mode == "drug" else [r["candidate"] for r in rs if r["rank"] > 20]
    K = sum(hit(*pr(c)) for c in pool); br = K / len(pool)
    popl = sorted(pool, key=lambda c: -deg[c])[:10] if mode == "drug" else popd[q]
    kp = sum(hit(*pr(c)) for c in popl)
    ka = {m: sum(hit(*pr(c)) for c in base[m][q]) for m in base}
    p = hypergeom.sf(k[42] - 1, len(pool), K, 10) if mode == "drug" else binom.sf(k[42] - 1, 10, br)
    ov = [len(set(tops[42]) & set(tops[s])) for s in (43, 44)]
    ho = {sd: [(r["candidate"], r["rank"]) for r in seed[sd] if r["query"] == q and r.get("status", "").startswith("held")] for sd in seed}
    hos = "; ".join(f"{c} {'/'.join(str(dict(ho[sd]).get(c, '>')) for sd in (42, 43, 44))}" for c, _ in ho[42])
    res[q] = dict(mode=mode, n=rs[0]["n_candidates"], pl=k, base=br, pop=kp, aa=ka["AA"], ppr=ka["PPR-rw"], p=p, overlap=ov, heldout=hos, tops=tops)
    lines.append(f"| {q} | {rs[0]['n_candidates']} | {k[42]} | {k[43]} | {k[44]} | {ov[0]}, {ov[1]} | {br:.2f} | {kp} | {ka['AA']} | {ka['PPR-rw']} | {p:.1e} | {hos} |")
print("\n".join(lines))
open(f"{OUT}/summary_final.md", "w").write("\n".join(lines) + "\n")
json.dump(res, open(f"{OUT}/summary_final.json", "w"), indent=1)
