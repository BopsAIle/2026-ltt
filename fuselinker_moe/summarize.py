"""Summarize FuseLinker-MoE benchmark & ablation results from JSONL logs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_recs(ds: str) -> list[dict]:
    p = RESULTS_DIR / f"results_{ds}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def summarize():
    for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"):
        recs = load_recs(ds)
        if not recs:
            continue
        print(f"\n=== {ds} ===")
        grouped: dict[tuple[str, str], dict[int, dict]] = {}
        for r in recs:
            grouped.setdefault((r["encoder"], r["tag"]), {})[r["seed"]] = r
        for (enc, tag), seed_map in grouped.items():
            rs = [seed_map[s] for s in sorted(seed_map)]
            c4 = [next(x for x in r["test"] if x["slice"] == "c4_overall") for r in rs]
            c2 = [next(x for x in r["test"] if x["slice"] == "c2_one_seen") for r in rs]
            mrr = np.mean([x["MRR"] for x in c4])
            std = np.std([x["MRR"] for x in c4], ddof=1) if len(c4) > 1 else 0.0
            h1 = np.mean([x["H@1"] for x in c4])
            h3 = np.mean([x["H@3"] for x in c4])
            h10 = np.mean([x["H@10"] for x in c4])
            mr = np.mean([x["MR"] for x in c4])
            c2_s = f"{np.mean([x['MRR'] for x in c2]):.4f}" if c2[0]["n_queries"] > 0 else "  -   "
            tm = np.mean([r["train_time_s"] for r in rs])
            s_str = ",".join(str(s) for s in sorted(seed_map))
            print(
                f"  {enc:10s} {tag:18s} (s={s_str:8s}) | c4={mrr:.4f}±{std:.4f} H1={h1:.4f} H3={h3:.4f} H10={h10:.4f} MR={mr:6.1f} | c2={c2_s} | {tm:.0f}s"
            )


if __name__ == "__main__":
    summarize()
