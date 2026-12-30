#!/usr/bin/env python3
"""Helper for P1.2 note: test (lr=1e-3, reg=1e-2) on PrimeKG seed 42 for bilinear KGE models
(DistMult, ComplEx, Analogy, RESCAL); if valid_mrr beats the (lr=3e-3, reg=0.0) run,
automatically run seeds 43 & 44 with (lr=1e-3, reg=1e-2).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSONL = ROOT / "baselines_kge" / "out" / "results_primekg.jsonl"


def load_done() -> dict[tuple[str, int, str], dict]:
    res = {}
    if not OUT_JSONL.exists():
        return res
    for line in OUT_JSONL.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        res[(r["model"], int(r["seed"]), r["tag"])] = r
    return res


def run_one(model: str, seed: int, tag: str) -> None:
    if (model, seed, tag) in load_done():
        print(f"[SKIP] primekg {model} s{seed} {tag} already recorded", flush=True)
        return
    cmd = [
        sys.executable, "-m", "baselines_kge.run_kge",
        "--data", "primekg", "--model", model,
        "--dim", "384", "--lr", "1e-3", "--reg", "1e-2",
        "--seed", str(seed), "--max_epochs", "4", "--eval_every", "1", "--patience", "2",
        "--batch", "2048", "--valid_subset", "0", "--test_subset", "0",
        "--save_ranks", "--tag", tag,
    ]
    print(f"[RUN ] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["DistMult", "ComplEx", "Analogy", "RESCAL"])
    args = ap.parse_args()

    tag_reg = "_a100_d384_ep4_full_reg1e2"
    run_one(args.model, 42, tag_reg)

    done = load_done()
    base = done.get((args.model, 42, "_a100_d384_ep4_full"))
    reg = done.get((args.model, 42, tag_reg))
    base_val = float(base["best_valid_mrr"]) if base else -1.0
    reg_val = float(reg["best_valid_mrr"]) if reg else -1.0
    print(f"[COMPARE] {args.model} s42 valid: base(3e-3,0.0)={base_val:.5f} vs reg(1e-3,1e-2)={reg_val:.5f}", flush=True)

    if reg_val > base_val:
        for s in (43, 44):
            run_one(args.model, s, tag_reg)
    else:
        print(f"[KEEP BASE] {args.model} base config won on valid — skipping s43,44 for reg1e2", flush=True)


if __name__ == "__main__":
    main()
