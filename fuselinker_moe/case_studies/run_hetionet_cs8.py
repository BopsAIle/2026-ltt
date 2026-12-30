"""Case Study 2: Hetionet Drug Repurposing (CS8) for FL-MoE (3 seeds + ensemble + strict CT.gov).

Follows the exact protocol of case-study/repurpose_cs8/:
  - 8 drugs (predict Disease out of 133-136 non-train CtD candidates)
  - 2 diseases (predict Compound out of 1,514-1,523 non-train CtD candidates)
  - 3 seeds {42, 43, 44} PubMedBERT + mean-rank ensemble (ties broken by candidate name)
  - Strict ClinicalTrials.gov interventional evidence verification (reusing strict_cache.json
    and querying CT.gov API v2 via strict_ct.py rules for any new pair)
  - Compares against base rate, Pop, AA, and PPR-rw.
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom, hypergeom

ROOT = Path(__file__).resolve().parents[2]
CS8_REF = ROOT / "case-study/repurpose_cs8/out"
OUT = ROOT / "fuselinker_moe/case_studies/out_hetionet_cs8"
CKPT_DIR = ROOT / "fuselinker_moe/out/ckpts"

for p in (str(ROOT), str(ROOT / "case-study/repurpose_cs8/scripts"), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fuselinker_plus import data as fdata  # noqa: E402
from moe_scorer import MoEScorer  # noqa: E402
import strict_ct  # noqa: E402

SEEDS = [42, 43, 44]
QUERIES = [
    ("drug", "Compound::DB00398"),    # Sorafenib
    ("drug", "Compound::DB00331"),    # Metformin
    ("drug", "Compound::DB01041"),    # Thalidomide
    ("drug", "Compound::DB00203"),    # Sildenafil
    ("drug", "Compound::DB00619"),    # Imatinib
    ("drug", "Compound::DB00877"),    # Sirolimus
    ("drug", "Compound::DB00313"),    # Valproic Acid
    ("drug", "Compound::DB01076"),    # Atorvastatin
    ("disease", "Disease::DOID:10652"),  # Alzheimer's disease
    ("disease", "Disease::DOID:2377"),   # multiple sclerosis
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="pubmedbert", choices=["pubmedbert", "bert", "flant5"])
    ap.add_argument("--vram_frac", type=float, default=0.0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out_dir = OUT if args.encoder == "pubmedbert" else (OUT / args.encoder)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    if dev.type == "cuda" and 0.0 < args.vram_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, device=dev)

    kg = fdata.load_kg("hetionet_aligned")
    d = kg.data_dir
    nm = json.load(open(os.path.join(d, "fp_names_rich.json")))
    e2i = pickle.load(open(os.path.join(d, "entity2index.pkl"), "rb"))
    i2e = {v: k for k, v in e2i.items()}
    r2i = pickle.load(open(os.path.join(d, "relation2index.pkl"), "rb"))
    CtD = r2i[("head", "CtD", "tail")]
    CpD = r2i[("head", "CpD", "tail")]
    N, R = kg.num_nodes, kg.num_rels
    types = np.array([nm[i2e[i]]["type"] for i in range(N)])

    def edges(data, r):
        arr = np.asarray(data)
        arr = arr[arr[:, 1] == r]
        return set(map(tuple, arr[:, [0, 2]].tolist()))

    tr_ctd = edges(kg.train_data, CtD)
    va_ctd = edges(kg.valid_data, CtD)
    te_ctd = edges(kg.test_data, CtD)
    all_cpd = edges(kg.train_data, CpD) | edges(kg.valid_data, CpD) | edges(kg.test_data, CpD)

    def status(pair):
        if pair in te_ctd:
            return "held-out test CtD"
        if pair in va_ctd:
            return "held-out valid CtD"
        return "novel" + (" (CpD known)" if pair in all_cpd else "")

    seed_rows = {}
    for sd in SEEDS:
        scorer = MoEScorer(CKPT_DIR / f"hetionet_{args.encoder}_s{sd}.pt", kg, device=dev)
        print(f"[CS8 FL-MoE s{sd}] summary={scorer.summary}", flush=True)
        rows = []
        for mode, ent in QUERIES:
            q = e2i[ent]
            if mode == "drug":
                sc = scorer.score_query(q, CtD).cpu().numpy()
                cand = np.where(types == "Disease")[0]
                pair = lambda x: (q, int(x))
            else:
                sc = scorer.score_query(q, CtD + R).cpu().numpy()
                cand = np.where(types == "Compound")[0]
                pair = lambda x: (int(x), q)
            cand = np.array([x for x in cand if pair(x) not in tr_ctd])
            order = cand[np.argsort(-sc[cand])]
            for k, x in enumerate(order, 1):
                rows.append(
                    {
                        "query": nm[ent]["name"],
                        "query_id": ent,
                        "mode": mode,
                        "rank": k,
                        "candidate": nm[i2e[x]]["name"],
                        "candidate_id": i2e[x],
                        "score": float(sc[x]),
                        "status": status(pair(x)),
                        "n_candidates": len(cand),
                    }
                )
        seed_rows[sd] = rows
        with open(out_dir / f"pred_s{sd}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        del scorer
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 3-seed mean rank ensemble (matching ensemble.py)
    rk = collections.defaultdict(dict)
    meta = {}
    for sd, rows in seed_rows.items():
        for r in rows:
            key = (r["query"], r["mode"], r["candidate"])
            rk[key][sd] = r["rank"]
            meta[key] = r
    byq = collections.defaultdict(list)
    for k, v in rk.items():
        assert len(v) == 3, k
        byq[k[:2]].append((sum(v.values()) / 3.0, k[2], v))

    ens_rows, ens_top10 = [], []
    for (q, mode), lst in byq.items():
        lst.sort()
        for i, (m_rk, c, v) in enumerate(lst, 1):
            r = dict(meta[(q, mode, c)])
            r.update(rank=i, mean_rank=m_rk, seed_ranks=[v[42], v[43], v[44]])
            ens_rows.append(r)
            if i <= 10:
                ens_top10.append(r)

    with open(out_dir / "pred_ens.jsonl", "w") as f:
        for r in ens_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "pred_ens_top10.jsonl", "w") as f:
        for r in ens_top10:
            f.write(json.dumps(r) + "\n")

    # Strict CT.gov verification (offline-safe fallback when cache/reference files are absent)
    cache_path = out_dir / "strict_cache.json"
    ref_cache_p = CS8_REF / "strict_cache.json"
    if not ref_cache_p.exists() or not (CS8_REF / "pred_drugs_all.jsonl").exists():
        held_test = [r for r in ens_rows if r["status"] == "held-out test CtD"]
        held_val = [r for r in ens_rows if r["status"] == "held-out valid CtD"]
        summary_offline = {
            "encoder": args.encoder,
            "n_queries": len(QUERIES),
            "n_held_test_ctd": len(held_test),
            "held_test_mrr": float(np.mean([1.0 / r["rank"] for r in held_test])) if held_test else None,
            "held_test_h10": float(np.mean([r["rank"] <= 10 for r in held_test])) if held_test else None,
            "n_held_valid_ctd": len(held_val),
            "top10_count": len(ens_top10),
        }
        (out_dir / "summary_cs8_offline.json").write_text(json.dumps(summary_offline, indent=2))
        print(f"[CS8 {args.encoder} offline summary] {summary_offline}", flush=True)
        return
    local_cache = json.load(open(ref_cache_p))
    strict_ct.cache = local_cache

    to_check = set()
    for sd in SEEDS:
        for r in seed_rows[sd]:
            if r["rank"] <= 10:
                to_check.add((r["query"], r["candidate"]) if r["mode"] == "drug" else (r["candidate"], r["query"]))
    for r in ens_top10:
        to_check.add((r["query"], r["candidate"]) if r["mode"] == "drug" else (r["candidate"], r["query"]))

    missing = sorted(p for p in to_check if f"{p[0]}||{p[1]}" not in strict_ct.cache)
    print(f"[CS8 CT.gov] total top-10 unique pairs={len(to_check)}, missing from cache={len(missing)}", flush=True)
    if missing:
        def _safe(p):
            try:
                strict_ct.strict(*p)
            except Exception as ex:
                print("CT ERR", p, ex, flush=True)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(_safe, missing))
    with open(cache_path, "w") as f:
        json.dump(strict_ct.cache, f, indent=1)

    # Compute full summary mirroring summarize_final.py
    L_ref = lambda fn: [json.loads(l) for l in open(CS8_REF / fn)]
    ref_full = L_ref("pred_drugs_all.jsonl") + L_ref("pred_dis_eval.jsonl")
    popd = collections.defaultdict(list)
    for r in L_ref("pred_dis_pop.jsonl"):
        popd[r["query"]].append(r["candidate"])
    base = {m: collections.defaultdict(list) for m in ("AA", "PPR-rw")}
    for m in base:
        for r in L_ref(f"pred_base_{m}.jsonl"):
            base[m][r["query"]].append(r["candidate"])

    deg = collections.Counter()
    for l in open(os.path.join(d, "train.tsv")):
        h, rel, t = l.rstrip("\n").split("\t")
        if rel == "CtD":
            deg[nm[h]["name"]] += 1
            deg[nm[t]["name"]] += 1

    hit = lambda dr, ds: len(strict_ct.cache.get(f"{dr}||{ds}", [])) > 0
    order_q = [
        "Sorafenib", "Imatinib", "Thalidomide", "Sildenafil", "Sirolimus",
        "Metformin", "Atorvastatin", "Valproic Acid", "Alzheimer's disease", "multiple sclerosis",
    ]
    lines = [
        "| Truy vấn | #ứng viên | FL-MoE (ens) | 3 hạt giống | giao top-10 | Nền | Pop | AA | PPR-rw | p (ens) | Cạnh held-out (hạng s42/43/44) |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    res_json = {}
    for q in order_q:
        rs_ref = [r for r in ref_full if r["query"] == q]
        mode = rs_ref[0]["mode"]
        pr = (lambda c: (q, c)) if mode == "drug" else (lambda c: (c, q))
        tops_sd = {sd: [r["candidate"] for r in seed_rows[sd] if r["query"] == q and r["rank"] <= 10] for sd in SEEDS}
        tops_ens = [r["candidate"] for r in ens_top10 if r["query"] == q]
        k_sd = {sd: sum(hit(*pr(c)) for c in tops_sd[sd]) for sd in SEEDS}
        k_ens = sum(hit(*pr(c)) for c in tops_ens)

        pool = [r["candidate"] for r in rs_ref] if mode == "drug" else [r["candidate"] for r in rs_ref if r["rank"] > 20]
        K_pool = sum(hit(*pr(c)) for c in pool)
        br = K_pool / len(pool)
        popl = sorted(pool, key=lambda c: -deg[c])[:10] if mode == "drug" else popd[q]
        kp = sum(hit(*pr(c)) for c in popl)
        ka = {m: sum(hit(*pr(c)) for c in base[m][q]) for m in base}
        p_val = float(hypergeom.sf(k_ens - 1, len(pool), K_pool, 10) if mode == "drug" else binom.sf(k_ens - 1, 10, br))
        ov = [len(set(tops_sd[42]) & set(tops_sd[s])) for s in (43, 44)]

        ho = {
            sd: [(r["candidate"], r["rank"]) for r in seed_rows[sd] if r["query"] == q and r["status"].startswith("held")]
            for sd in SEEDS
        }
        hos = "; ".join(f"{c} ({'/'.join(str(dict(ho[sd]).get(c, '-')) for sd in SEEDS)})" for c, _ in ho[42])

        n_cand = seed_rows[42][[r["query"] for r in seed_rows[42]].index(q)]["n_candidates"]
        res_json[q] = {
            "mode": mode, "n_candidates": n_cand, "ens_p10": k_ens, "seed_p10": k_sd,
            "overlap_42": ov, "base_rate": br, "pop": kp, "aa": ka["AA"], "ppr_rw": ka["PPR-rw"],
            "p_ens": p_val, "heldout": hos,
            "top10_ens": [
                {
                    "rank": r["rank"], "candidate": r["candidate"], "status": r["status"],
                    "seed_ranks": r["seed_ranks"],
                    "ct_hits": strict_ct.cache.get(f"{pr(r['candidate'])[0]}||{pr(r['candidate'])[1]}", [])[:2],
                }
                for r in ens_top10 if r["query"] == q
            ],
        }
        lines.append(
            f"| {q} | {n_cand} | **{k_ens}** | {k_sd[42]}/{k_sd[43]}/{k_sd[44]} | {ov[0]}, {ov[1]} | "
            f"{br:.2f} | {kp} | {ka['AA']} | {ka['PPR-rw']} | {p_val:.1e} | {hos or '–'} |"
        )

    md_txt = "\n".join(lines) + "\n"
    (OUT / "summary_cs8.md").write_text(md_txt)
    (OUT / "summary_cs8.json").write_text(json.dumps(res_json, indent=2))
    print("\n" + md_txt)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
