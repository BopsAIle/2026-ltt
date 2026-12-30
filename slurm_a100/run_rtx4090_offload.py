#!/usr/bin/env python3
"""Autonomous RTX 4090 offload runner for 2026-ltt FL-MoE baseline tasks.

Usage:
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --dry-run
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0
  # Multi-GPU 4090 (e.g. 2 GPUs):
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 0 --stage fast_and_small
  python3 slurm_a100/run_rtx4090_offload.py --mode dedicated --gpu 1 --stage primekg_heavy
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLURM_DIR = ROOT / "slurm_a100"
MANIFEST_DIR = SLURM_DIR / "manifests"
DONE_DIR = SLURM_DIR / "done"
LOG_DIR = SLURM_DIR / "logs"


def build_plan(mode: str, stage: str) -> list[tuple[str, str, list[int]]]:
    """Return ordered list of (wave_name, manifest_file, array_indices)."""
    # Group 1: Fast & small-KG tasks (quickest results first)
    fast_and_small: list[tuple[str, str, list[int]]] = [
        ("ltt-w3a-smallkg", "wave3a_smallkg_bench.tsv",   [9, 10, 11, 21, 22, 23, 33, 34, 35, 36, 37, 38, 39]),
        ("ltt-w3b-auc",     "wave3b_auc_bench_stats.tsv", [2, 3, 4] if mode == "dedicated" else [2]),
        ("ltt-w14-redgnn",  "wave14_p14_redgnn.tsv",      [0, 1, 2]),
        ("ltt-w1-p1",       "wave1_p1_baselines.tsv",     list(range(36, 84)) + ([34, 35] if mode == "dedicated" else [])),
    ]
    # Group 2: PrimeKG tasks (B0 + 8 KGE d384 -> then 4 bilinear sweeps)
    # IMPORTANT: indices 6..29 MUST finish before 30..33!
    primekg_heavy: list[tuple[str, str, list[int]]] = [
        ("ltt-w04-p04", "wave04_p04_klar_b0.tsv", list(range(27, 36))),
        ("ltt-w1-p1",   "wave1_p1_baselines.tsv", list(range(6, 30)) + [30, 31, 32, 33]),
    ]

    if stage == "fast_and_small":
        return fast_and_small
    if stage == "primekg_heavy":
        return primekg_heavy
    return fast_and_small + primekg_heavy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dedicated", "shared"], default="dedicated",
                    help="dedicated=106 tasks (>=20GB free VRAM); shared=102 tasks (~11-14GB free VRAM)")
    ap.add_argument("--stage", choices=["all", "fast_and_small", "primekg_heavy"], default="all")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter with torch+dgl")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    plan = build_plan(args.mode, args.stage)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["DGLBACKEND"] = "pytorch"
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")

    queue: list[tuple[str, int, str, str]] = []
    for wave, mf_name, indices in plan:
        lines = [l for l in (MANIFEST_DIR / mf_name).read_text().splitlines() if l.strip()]
        for idx in indices:
            row = lines[idx]
            task_id, raw_cmd = row.split("\t", 1)
            cmd = raw_cmd.replace("{PYTHON}", args.python)
            queue.append((wave, idx, task_id, cmd))

    print(
        f"=== RTX 4090 Offload Plan | mode={args.mode} | stage={args.stage} | gpu={args.gpu} | total={len(queue)} tasks ===",
        flush=True,
    )
    if args.dry_run:
        for i, (wave, idx, tid, cmd) in enumerate(queue, 1):
            done = (DONE_DIR / wave / f"{tid}.done").exists()
            st = "SKIP(done)" if done else "RUN"
            print(f"[{i:3d}/{len(queue)}] {st:10s} | {wave}[{idx:2d}] {tid} :: {cmd}")
        return

    fail_log = LOG_DIR / "rtx4090_failures.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ok_cnt = skip_cnt = fail_cnt = 0

    for i, (wave, idx, tid, cmd) in enumerate(queue, 1):
        done_file = DONE_DIR / wave / f"{tid}.done"
        log_file = LOG_DIR / wave / f"{tid}.log"
        done_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        if done_file.exists():
            skip_cnt += 1
            print(f"[{i:3d}/{len(queue)}] [SKIP] {wave}/{tid} (already done)", flush=True)
            continue

        t0 = time.time()
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{i:3d}/{len(queue)}] [START {ts}] {wave}[{idx}] {tid}", flush=True)

        with open(log_file, "w") as lf:
            lf.write(f"=== RTX4090 OFFLOAD | {wave}[{idx}] {tid} | GPU={args.gpu} | START={ts} ===\n")
            lf.write(f"CMD: {cmd}\n\n")
            lf.flush()
            proc = subprocess.run(["bash", "-c", cmd], cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)

        dt = time.time() - t0
        if proc.returncode == 0:
            done_file.write_text(datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z") + " (rtx4090)\n")
            ok_cnt += 1
            print(f"[{i:3d}/{len(queue)}] [DONE  {dt/60:5.1f}m] {wave}/{tid}", flush=True)
        else:
            fail_cnt += 1
            msg = f"{datetime.now().isoformat()} | FAIL rc={proc.returncode} ({dt:.1f}s) | {wave}[{idx}] {tid} | log={log_file}\n"
            with open(fail_log, "a") as ff:
                ff.write(msg)
            print(f"[{i:3d}/{len(queue)}] [FAIL rc={proc.returncode} {dt/60:5.1f}m] {wave}/{tid} -> see {log_file}", flush=True)
            if args.stop_on_error:
                sys.exit(proc.returncode)

    print(f"\n=== FINISHED: ok={ok_cnt}, skipped={skip_cnt}, failed={fail_cnt}, total={len(queue)} ===", flush=True)
    if fail_cnt > 0:
        print(f"Check failures in: {fail_log}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
