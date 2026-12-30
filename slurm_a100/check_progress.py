#!/usr/bin/env python3
"""Progress dashboard & result summary for 2026-ltt A100 SLURM waves.

Usage:
  python3 slurm_a100/check_progress.py
"""
from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLURM_DIR = ROOT / "slurm_a100"
MANIFEST_DIR = SLURM_DIR / "manifests"
DONE_DIR = SLURM_DIR / "done"
LOG_DIR = SLURM_DIR / "logs"

WAVES = [
    ("ltt-w0-p0",       "wave0_p0_primekg.tsv",       "P0.1-P0.3: PrimeKG 2L/d384/4ep Full (PrismLink, FL-MoE, Lite)"),
    ("ltt-w0b-p0ext",   "wave0b_p0_extra.tsv",        "P0.2b (FL-MoE b600/b1200 s43-44) + P0.5 (PrismLink - Stage-1B)"),
    ("ltt-w04-p04",     "wave04_p04_klar_b0.tsv",     "P0.4: KLaR (b600, b1200, 4ep) + FuseLinker orig (B0) on PrimeKG"),
    ("ltt-w3a-smallkg", "wave3a_smallkg_bench.tsv",   "5-in-1 Small KGs (ckpts + ranks + sampled-100 + A100 VRAM/Time)"),
    ("ltt-w3b-auc",     "wave3b_auc_bench_stats.tsv", "P3.3 (All-4-KG AUC + Softmax KGE) + P4.1 (Analyze/Eff) + P4.3 (Stat)"),
    ("ltt-w1-p1",       "wave1_p1_baselines.tsv",     "P1.1-P1.3: KGE/GNN Baselines (PrimeKG d384 + Het/Supp/KEGG d400/512)"),
    ("ltt-w14-redgnn",  "wave14_p14_redgnn.tsv",      "P1.4: RED-GNN Path-Based GNN (4 KGs x 3s) + Final Paired Stat Test"),
    ("ltt-w2-p2",       "wave2_p2_uniform.tsv",       "P2: Uniform Architecture & Hyperparam Control across 4 KGs"),
    ("ltt-w34-cs",      "wave34_p34_casestudies.tsv", "P3.4: Multi-Encoder + Learned-Rival Case Studies (Lite & FL-MoE)"),
    ("ltt-w4-lite-abl", "wave4_p3_lite_abl.tsv",      "P3.1: PrismLink-Lite Ablation + Channel Leave-One-Out"),
    ("ltt-w5-moe-abl",  "wave5_p3_moe_abl.tsv",       "P3.2: FuseLinker-MoE Ablation across 4 KGs"),
]


def main() -> None:
    print("=" * 80)
    print("2026-ltt A100 SLURM EXPERIMENT PROGRESS")
    print("=" * 80)

    total_all = 0
    done_all = 0
    failed_list: list[tuple[str, str, Path]] = []

    for wave, mf_name, desc in WAVES:
        mf = MANIFEST_DIR / mf_name
        if not mf.exists():
            continue
        tasks = [line.split("\t", 1)[0] for line in mf.read_text().splitlines() if line.strip()]
        done = [t for t in tasks if (DONE_DIR / wave / f"{t}.done").exists()]
        logged_not_done = [
            t for t in tasks
            if not (DONE_DIR / wave / f"{t}.done").exists()
            and (LOG_DIR / wave / f"{t}.log").exists()
        ]
        total_all += len(tasks)
        done_all += len(done)
        pct = 100.0 * len(done) / max(len(tasks), 1)
        print(f"  {wave:16s} | {len(done):3d}/{len(tasks):3d} ({pct:5.1f}%) | active/fail={len(logged_not_done):2d} | {desc}")
        for t in logged_not_done:
            failed_list.append((wave, t, LOG_DIR / wave / f"{t}.log"))

    print("-" * 80)
    print(f"  TOTAL            | {done_all:3d}/{total_all:3d} ({100.0*done_all/max(total_all,1):5.1f}%)")
    print("=" * 80)

    # Show current SLURM queue for ltt-*
    try:
        out = subprocess.check_output(
            ["squeue", "-u", Path.home().name, "-o", "%.18i %.16j %.8T %.10M %.10l %R"],
            text=True, stderr=subprocess.DEVNULL,
        )
        ltt_lines = [l for l in out.splitlines() if "ltt-" in l or "JOBID" in l]
        if len(ltt_lines) > 1:
            print("\nActive/Pending SLURM jobs (ltt-*):")
            for l in ltt_lines:
                print(" ", l)
    except Exception:
        pass

    # Summarize newly added A100 results
    print("\n--- A100 Results Recorded So Far ---")
    for label, p in [
        ("PrismLink (v2)", ROOT / "fuselinker_v2/results/results_v2.csv"),
        ("PrismLink-Lite", ROOT / "prismlink_lite/results/results_v2.csv"),
    ]:
        if p.exists():
            with open(p) as f:
                a100_rows = [r for r in csv.DictReader(f) if "_a100" in r.get("tag", "")]
            by_key = defaultdict(list)
            for r in a100_rows:
                by_key[(r["data"], r["encoder"], r["tag"])].append(float(r["c4_MRR"]))
            if by_key:
                print(f"\n[{label}] ({len(a100_rows)} _a100 rows):")
                for (ds, enc, tag), vals in sorted(by_key.items()):
                    mean = sum(vals) / len(vals)
                    print(f"  {ds:16s} {enc:11s} {tag:24s} n={len(vals)} c4_MRR={mean:.4f}")

    moe_dir = ROOT / "fuselinker_moe/results"
    moe_by_key = defaultdict(list)
    for jp in sorted(moe_dir.glob("results_*.jsonl")):
        for line in jp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "_a100" in r.get("tag", ""):
                c4 = next((x for x in r["test"] if x["slice"] == "c4_overall"), None)
                if c4:
                    moe_by_key[(r["data"], r["encoder"], r["tag"])].append(float(c4["MRR"]))
    if moe_by_key:
        print(f"\n[FuseLinker-MoE] ({sum(len(v) for v in moe_by_key.values())} _a100 rows):")
        for (ds, enc, tag), vals in sorted(moe_by_key.items()):
            mean = sum(vals) / len(vals)
            print(f"  {ds:16s} {enc:11s} {tag:24s} n={len(vals)} c4_MRR={mean:.4f}")

    kge_dir = ROOT / "baselines_kge/out"
    kge_by_key = defaultdict(list)
    for jp in sorted(kge_dir.glob("results_*.jsonl")):
        for line in jp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "_a100" in r.get("tag", ""):
                c4 = next((x for x in r["test"] if x["slice"] == "c4_overall"), None)
                if c4:
                    kge_by_key[(r["data"], r["model"], r["tag"])].append(float(c4["MRR"]))
    if kge_by_key:
        print(f"\n[Baselines KGE] ({sum(len(v) for v in kge_by_key.values())} _a100 rows):")
        for (ds, model, tag), vals in sorted(kge_by_key.items()):
            mean = sum(vals) / len(vals)
            print(f"  {ds:16s} {model:11s} {tag:24s} n={len(vals)} c4_MRR={mean:.4f}")

    for auc_p in [
        ROOT / "prismlink_lite/results/auc_aurc_primekg.json",
        ROOT / "fuselinker_moe/results/auc_aurc_primekg.json",
    ]:
        if auc_p.exists():
            print(f"\n[OK] AUC/AURC PrimeKG file ready: {auc_p}")

    klar_p = ROOT / "klar/output/primekg/results_primekg_a100.jsonl"
    if klar_p.exists():
        klar_by_key = defaultdict(list)
        for line in klar_p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            c4 = next((x for x in r["test_rows"] if x["protocol"] == "full" and x["slice"] == "c4_overall"), None)
            if c4:
                klar_by_key[(r["budget"], r["encoder"])].append(float(c4["MRR"]))
        if klar_by_key:
            print(f"\n[KLaR PrimeKG] ({sum(len(v) for v in klar_by_key.values())} runs):")
            for (bud, enc), vals in sorted(klar_by_key.items()):
                print(f"  primekg          {bud:11s} {enc:24s} n={len(vals)} c4_MRR={sum(vals)/len(vals):.4f}")

    b0_p = ROOT / "fuselinker_plus/results/results.csv"
    if b0_p.exists():
        b0_by_key = defaultdict(list)
        with open(b0_p) as f:
            for r in csv.DictReader(f):
                if r.get("dataset") == "primekg" and r.get("config") == "B0" and r.get("protocol") == "full" and r.get("slice") == "c4_overall" and "_a100" in r.get("run_dir", ""):
                    b0_by_key[r["encoder"]].append(float(r["MRR"]))
        if b0_by_key:
            print(f"\n[FuseLinker Orig B0 PrimeKG] ({sum(len(v) for v in b0_by_key.values())} runs):")
            for enc, vals in sorted(b0_by_key.items()):
                print(f"  primekg          B0          {enc:24s} n={len(vals)} c4_MRR={sum(vals)/len(vals):.4f}")

    if failed_list:
        print(f"\n--- Tasks with logs but no .done ({len(failed_list)}) [currently running or failed] ---")
        for wave, t, lp in failed_list[:20]:
            print(f"  {wave}/{t} -> {lp}")


if __name__ == "__main__":
    main()
