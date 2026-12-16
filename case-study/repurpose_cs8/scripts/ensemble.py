"""CS8: 3-seed ensemble = mean rank over seeds 42/43/44 (ties broken by name). Writes out/pred_ens.jsonl (full) and
out/pred_ens_top10.jsonl."""
import json, collections
OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
L = lambda f: [json.loads(l) for l in open(f"{OUT}/{f}")]
seeds = {42: L("pred_drugs_all.jsonl") + L("pred_ad_all.jsonl"), 43: L("pred_s43.jsonl"), 44: L("pred_s44.jsonl")}
rk = collections.defaultdict(dict); meta = {}
for sd, rows in seeds.items():
    for r in rows:
        rk[(r["query"], r["mode"], r["candidate"])][sd] = r["rank"]; meta[(r["query"], r["mode"], r["candidate"])] = r
byq = collections.defaultdict(list)
for k, v in rk.items():
    assert len(v) == 3, k
    byq[k[:2]].append((sum(v.values()) / 3, k[2], v))
out, top = [], []
for (q, mode), lst in byq.items():
    lst.sort()
    for i, (m, c, v) in enumerate(lst, 1):
        r = dict(meta[(q, mode, c)]); r.update(rank=i, mean_rank=m, seed_ranks=[v[42], v[43], v[44]]); out.append(r)
        if i <= 10: top.append(r)
open(f"{OUT}/pred_ens.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out))
open(f"{OUT}/pred_ens_top10.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in top))
for r in top: print(r["query"][:14], r["rank"], r["candidate"], r["seed_ranks"], r["status"])
