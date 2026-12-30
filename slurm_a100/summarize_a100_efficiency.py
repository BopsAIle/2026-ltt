#!/usr/bin/env python3
"""Aggregate same-hardware A100 Efficiency Benchmark (P4.1):
Train Time, Total Time, Peak VRAM (MB), Trainable Params for PrismLink vs PrismLink-Lite vs FL-MoE across 4 KGs.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")
TAGS_MATCH = ("_a100_2l_ep4_full", "_a100_full", "_cs")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect() -> dict:
    sources = [
        ("PrismLink", ROOT / "fuselinker_v2" / "results"),
        ("PrismLink-Lite", ROOT / "prismlink_lite" / "results"),
        ("FL-MoE", ROOT / "fuselinker_moe" / "results"),
    ]
    out: dict = {}
    for ds in DATASETS:
        out[ds] = {}
        for label, rdir in sources:
            rows = load_jsonl(rdir / f"results_{ds}.jsonl")
            # Prefer A100 runs with peak_vram_mb recorded & encoder=pubmedbert
            cand = [
                r for r in rows
                if r.get("encoder") == "pubmedbert"
                and r.get("peak_vram_mb") is not None
                and any(r.get("tag", "") == t for t in TAGS_MATCH)
            ]
            # Deduplicate by seed (keep latest)
            by_seed = {}
            for r in cand:
                by_seed[int(r["seed"])] = r
            if not by_seed:
                continue
            vals = list(by_seed.values())
            c4s = [next(x["MRR"] for x in r["test"] if x["slice"] == "c4_overall") for r in vals]
            out[ds][label] = {
                "n_seeds": len(vals),
                "c4_MRR": float(np.mean(c4s)),
                "train_time_s": float(np.mean([r["train_time_s"] for r in vals])),
                "total_time_s": float(np.mean([r["total_time_s"] for r in vals])),
                "infer_time_s": float(np.mean([max(r["total_time_s"] - r["train_time_s"], 0.0) for r in vals])),
                "peak_vram_mb": float(np.mean([r["peak_vram_mb"] for r in vals])),
                "trainable_params": int(vals[0]["trainable_params"]),
            }
    return out


def main() -> None:
    data = collect()
    out_dir = ROOT / "prismlink_lite" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a100_efficiency_benchmark.json").write_text(json.dumps(data, indent=2))

    lines = [
        "# A100 Same-Hardware Efficiency Benchmark (P4.1)",
        "",
        "| Dataset | Model | #s | c4 MRR | Train (s) | Infer+Eval (s) | Peak VRAM (MB) | Trainable Params |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for label in ("PrismLink", "PrismLink-Lite", "FL-MoE"):
            r = data.get(ds, {}).get(label)
            if not r:
                continue
            lines.append(
                f"| {ds} | {label} | {r['n_seeds']} | {r['c4_MRR']:.4f} | "
                f"{r['train_time_s']:.1f} | {r['infer_time_s']:.1f} | "
                f"{r['peak_vram_mb']:.0f} | {r['trainable_params']:,} |"
            )
    md = "\n".join(lines) + "\n"
    (out_dir / "a100_efficiency_benchmark.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
