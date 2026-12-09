"""Summarise E1: for each (data, model) the configuration selected on seed 42 (best valid MRR)
and its three seeds; mean ± sample std of test metrics per slice. Smoke runs are ignored."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "baselines_kge" / "out"

# reference rows already in the paper (PubMedBERT, 3 seeds, full filtered)
REF = {
    "kegg50k": {"Pop": (0.071, None), "KLaR": (0.319, None), "FuseLinker++": (0.491, None)},
    "hetionet_aligned": {"Pop": (0.037, 0.077), "KLaR": (0.049, 0.041), "FuseLinker++": (0.056, 0.095)},
    "suppkg_v1": {"Pop": (0.061, None), "KLaR": (0.050, 0.024), "FuseLinker++": (0.063, 0.062)},
    # PrimeKG: seed 42, 600 steps x 2,048 triples, same 50,000-edge test subset
    "primekg": {"Pop": (0.212, None), "KLaR": (0.127, 0.011), "FuseLinker++": (0.196, 0.141)},
}

runs = [json.loads(l) for f in sorted(OUT.glob("results*.jsonl")) for l in f.read_text().splitlines()]
runs = [r for r in runs if r["tag"] != "smoke"]
by = defaultdict(list)
for r in runs:
    budget = "A(1200 bước)" if r["tag"].startswith("_b1200") else "B(đầy đủ)"
    data = r["data"] if r["data"] != "primekg" else f"primekg {budget}"
    by[(data, r["model"])].append(r)

out_rows = []
for (data, model), rs in sorted(by.items()):
    grid42 = [r for r in rs if r["seed"] == 42]
    if not grid42:
        continue
    sel = max(grid42, key=lambda r: r["best_valid_mrr"])
    seeds = [sel] + [r for r in rs if r["seed"] in (43, 44) and r["tag"] == sel["tag"]]

    def stat(slice_, key):
        v = [next(x for x in r["test"] if x["slice"] == slice_)[key] for r in seeds]
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    row = {"data": data, "model": model, "config": sel["tag"].lstrip("_"), "n_seeds": len(seeds),
           "valid_mrr_s42": sel["best_valid_mrr"], "train_time_s": float(np.mean([r["train_time_s"] for r in seeds]))}
    for k in ("MRR", "H@1", "H@10", "MR"):
        row[f"c4_{k}"] = stat("c4_overall", k)
    c2n = next(x for x in sel["test"] if x["slice"] == "c2_one_seen")["n_queries"]
    row["c2_MRR"] = stat("c2_one_seen", "MRR") if c2n else None
    out_rows.append(row)

for data in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg A(1200 bước)", "primekg B(đầy đủ)"):
    rows = sorted([r for r in out_rows if r["data"] == data], key=lambda r: -r["c4_MRR"][0])
    if not rows:
        continue
    print(f"\n=== {data} ===")
    print(f"{'model':10s} {'config':24s} n  {'MRR':>15s} {'H@1':>7s} {'H@10':>7s} {'MR':>8s} {'c2 MRR':>8s}  time")
    for r in rows:
        c2 = f"{r['c2_MRR'][0]:.3f}" if r["c2_MRR"] else "  -"
        print(f"{r['model']:10s} {r['config']:24s} {r['n_seeds']}  {r['c4_MRR'][0]:.3f} ± {r['c4_MRR'][1]:.3f}  "
              f"{r['c4_H@1'][0]:.3f}  {r['c4_H@10'][0]:.3f} {r['c4_MR'][0]:8.1f} {c2:>8s}  {r['train_time_s']:.0f}s")
    for name, (c4, c2) in REF[data.split()[0]].items():
        print(f"{name:10s} {'(bài báo)':24s}    {c4:.3f}" + (f"{'':31s}{c2:.3f}" if c2 else ""))

json.dump(out_rows, open(OUT / "summary_e1.json", "w"), indent=1, ensure_ascii=False)
