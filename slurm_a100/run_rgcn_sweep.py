#!/usr/bin/env python3
"""Helper for P1.3a: Sweep RGCN lr in {1e-3, 3e-3} on seed 42, pick best valid_mrr,
then run seeds 43 & 44 with the selected lr (dim=400, batch=2048, valid_subset=0).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "baselines_kge" / "out"


def load_done(dataset: str) -> dict[tuple[str, int, str], dict]:
    path = OUT_DIR / f"results_{dataset}.jsonl"
    res: dict[tuple[str, int, str], dict] = {}
    if not path.exists():
        return res
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        res[(r["model"], int(r["seed"]), r["tag"])] = r
    return res


def run_one(dataset: str, lr: str, seed: int, tag: str) -> None:
    done = load_done(dataset)
    if ("RGCN", seed, tag) in done:
        print(f"[SKIP] {dataset} RGCN seed={seed} tag={tag} already recorded", flush=True)
        return
    cmd = [
        sys.executable, "-m", "baselines_kge.run_kge",
        "--data", dataset,
        "--model", "RGCN",
        "--dim", "400",
        "--lr", lr,
        "--reg", "0.0",
        "--seed", str(seed),
        "--batch", "2048",
        "--valid_subset", "0",
        "--save_ranks",
        "--tag", tag,
    ]
    print(f"[RUN ] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["hetionet_aligned", "suppkg_v1"])
    args = ap.parse_args()

    lrs = ["1e-3", "3e-3"]
    for lr in lrs:
        run_one(args.data, lr, 42, f"_a100_d400_b2048_lr{lr}")

    done = load_done(args.data)
    scored = []
    for lr in lrs:
        rec = done.get(("RGCN", 42, f"_a100_d400_b2048_lr{lr}"))
        if rec is not None:
            scored.append((float(rec["best_valid_mrr"]), lr))
    if not scored:
        raise RuntimeError(f"No seed-42 RGCN runs found for {args.data}")

    best_val, best_lr = max(scored, key=lambda x: x[0])
    print(f"[BEST] {args.data} RGCN seed=42 -> lr={best_lr} (valid_mrr={best_val:.5f})", flush=True)

    for seed in (43, 44):
        run_one(args.data, best_lr, seed, f"_a100_d400_b2048_lr{best_lr}")


if __name__ == "__main__":
    main()
