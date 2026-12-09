"""Head-to-Head Leaderboard Comparing FL++ v2 vs Traditional KGE/GNN Baselines, Heuristics, KLaR & FL++ v1.

Reads existing baseline JSONL/NPZ outputs in strictly read-only mode alongside `fuselinker_v2/results/`.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KGE_OUT = ROOT / "baselines_kge" / "out"
V2_OUT = ROOT / "fuselinker_v2" / "results"

PAPER_REFS = {
    "kegg50k": {
        "Pop": (0.071, None),
        "KLaR (PubMedBERT)": (0.319, None),
        "FuseLinker++ v1 (PubMedBERT)": (0.491, None),
    },
    "hetionet_aligned": {
        "Pop": (0.037, 0.077),
        "KLaR (PubMedBERT)": (0.049, 0.041),
        "FuseLinker++ v1 (PubMedBERT)": (0.056, 0.095),
    },
    "suppkg_v1": {
        "Pop": (0.061, 0.046),
        "KLaR (PubMedBERT)": (0.050, 0.024),
        "FuseLinker++ v1 (PubMedBERT)": (0.063, 0.062),
    },
    "primekg": {
        "Pop": (0.212, 0.036),
        "KLaR (PubMedBERT, 600st)": (0.127, 0.011),
        "FuseLinker++ v1 (PubMedBERT, 600st)": (0.196, 0.141),
    },
}


def load_records(paths):
    recs = []
    for p in paths:
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def summarize():
    kge_recs = [r for r in load_records(sorted(KGE_OUT.glob("results*.jsonl"))) if r.get("tag") != "smoke"]
    v2_recs = load_records(sorted(V2_OUT.glob("*.jsonl"))) if V2_OUT.exists() else []

    # Also include any standalone baseline checks saved in fuselinker_v2/results/baselines_extra.jsonl
    extra_kge = [r for r in v2_recs if r.get("model") != "FuseLinkerV2"]
    v2_only = [r for r in v2_recs if r.get("model") == "FuseLinkerV2"]
    all_kge = kge_recs + extra_kge

    by_kge = defaultdict(list)
    for r in all_kge:
        is_b1200 = str(r.get("tag", "")).startswith("_b1200") or r.get("max_steps") == 1200
        dkey = f"primekg_b1200" if (r["data"] == "primekg" and is_b1200) else r["data"]
        by_kge[(dkey, r["model"])].append(r)

    by_v2 = defaultdict(list)
    for r in v2_only:
        is_b1200 = r.get("max_steps") == 1200 or str(r.get("tag", "")).startswith("_b1200")
        dkey = f"primekg_b1200" if (r["data"] == "primekg" and is_b1200) else r["data"]
        mname = f"FL++ v2 ({r.get('encoder', 'pubmedbert')}{r.get('tag', '')})"
        by_v2[(dkey, mname)].append(r)

    datasets = ["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg_b1200", "primekg"]
    for dkey in datasets:
        rows = []
        # 1. Traditional KGE / GNN baselines (selected by seed 42 valid MRR, aggregated across seeds 42..44)
        for (dk, m), rs in sorted(by_kge.items()):
            if dk != dkey:
                continue
            g42 = [x for x in rs if x["seed"] == 42]
            if not g42:
                continue
            sel = max(g42, key=lambda x: x["best_valid_mrr"])
            # Deduplicate seeds keeping latest
            seed_map = {42: sel}
            for x in rs:
                if x["seed"] in (43, 44) and x.get("tag") == sel.get("tag"):
                    seed_map[x["seed"]] = x
            seeds = list(seed_map.values())
            rows.append(_format_group(m, sel.get("tag", "").lstrip("_"), seeds, is_v2=False))

        # 2. FL++ v2 runs (deduplicated per seed keeping latest)
        for (dk, mname), rs in sorted(by_v2.items()):
            if dk != dkey:
                continue
            seed_map = {}
            for x in rs:
                seed_map[x["seed"]] = x
            seeds = [seed_map[k] for k in sorted(seed_map)]
            rows.append(_format_group(mname, f"d{seeds[0].get('dim')}", seeds, is_v2=True))

        if not rows:
            continue

        base_ds = "primekg" if dkey.startswith("primekg") else dkey
        for ref_name, (c4_mrr, c2_mrr) in PAPER_REFS.get(base_ds, {}).items():
            rows.append(
                {
                    "name": ref_name,
                    "cfg": "paper_ref",
                    "n": 0,
                    "mrr": c4_mrr,
                    "std": 0.0,
                    "h1": float("nan"),
                    "h10": float("nan"),
                    "mr": float("nan"),
                    "c2": c2_mrr,
                    "c2a": None,
                    "time": 0.0,
                    "is_v2": False,
                }
            )

        rows.sort(key=lambda x: -x["mrr"])
        print(f"\n==================== DATASET: {dkey} ====================")
        print(
            f"{'Rank':4s} {'Model':34s} {'Seeds':5s} {'c4 MRR':16s} {'H@1':7s} {'H@10':7s} {'MR':8s} {'c2 MRR':8s} {'c2:ans_new':10s} {'Time':6s}"
        )
        for idx, r in enumerate(rows, 1):
            mark = "🏆" if r["is_v2"] and idx == 1 else ("★ " if r["is_v2"] else "  ")
            ns = str(r["n"]) if r["n"] > 0 else "ref"
            mrr_s = f"{r['mrr']:.4f} ± {r['std']:.4f}" if r["n"] > 1 else f"{r['mrr']:.4f}         "
            h1_s = f"{r['h1']:.4f}" if not np.isnan(r["h1"]) else "  -   "
            h10_s = f"{r['h10']:.4f}" if not np.isnan(r["h10"]) else "  -   "
            mr_s = f"{r['mr']:7.1f}" if not np.isnan(r["mr"]) else "   -   "
            c2_s = f"{r['c2']:.4f}" if r["c2"] is not None else "   -  "
            c2a_s = f"{r['c2a']:.4f}" if r["c2a"] is not None else "    -   "
            tm_s = f"{r['time']:.0f}s" if r["time"] > 0 else "  -"
            print(
                f"{mark}{idx:<2d} {r['name']:34s} {ns:5s} {mrr_s:16s} {h1_s:7s} {h10_s:7s} {mr_s:8s} {c2_s:8s} {c2a_s:10s} {tm_s:6s}"
            )


def _format_group(name: str, cfg: str, seeds: list[dict], is_v2: bool) -> dict:
    def get_metric(sl, key):
        vals = [next(x for x in s["test"] if x["slice"] == sl)[key] for s in seeds]
        return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    mrr, std = get_metric("c4_overall", "MRR")
    h1, _ = get_metric("c4_overall", "H@1")
    h10, _ = get_metric("c4_overall", "H@10")
    mr, _ = get_metric("c4_overall", "MR")
    c2_nq = next(x for x in seeds[0]["test"] if x["slice"] == "c2_one_seen")["n_queries"]
    c2 = get_metric("c2_one_seen", "MRR")[0] if c2_nq > 0 else None

    c2a = None
    if is_v2 and "directional_c2" in seeds[0]:
        nq_a = seeds[0]["directional_c2"]["c2_answer_unseen"]["n_queries"]
        if nq_a > 0:
            c2a = float(np.mean([s["directional_c2"]["c2_answer_unseen"]["MRR"] for s in seeds]))

    return {
        "name": name,
        "cfg": cfg,
        "n": len(seeds),
        "mrr": mrr,
        "std": std,
        "h1": h1,
        "h10": h10,
        "mr": mr,
        "c2": c2,
        "c2a": c2a,
        "time": float(np.mean([s.get("train_time_s", 0.0) for s in seeds])),
        "is_v2": is_v2,
    }


if __name__ == "__main__":
    summarize()
