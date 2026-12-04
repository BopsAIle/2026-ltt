"""Task 5 - mean +- std over seeds, per protocol and slice, plus deltas along the 3-Stage ablation ladder.

  FuseLinker2026/.venv/bin/python -m fuselinker_plus.summarize --dataset kegg50k
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fuselinker_plus.fl_common import DEFAULT_RESULTS_CSV

LADDER = ["B0", "B1", "+gate", "+ppr", "stage1a-only", "stage1b-only", "full-3stage"]
ALTS = ["alt-joint", "alt-serial", "alt-gate"]
ORDER = LADDER + ALTS
SLICES = ["c1_train_seen", "c2_one_seen", "c3_both_unseen", "c4_overall"]
METRICS = ["MRR", "H@1", "H@3", "H@10", "MR"]
DEG_METRICS = [
    "MRR_deg_le2",
    "MRR_deg_3_10",
    "MRR_deg_gt10",
    "H1_deg_le2",
    "H1_deg_3_10",
    "H1_deg_gt10",
]
DIAG = [
    "gamma_all",
    "gamma_deg_le2",
    "gamma_deg_3_10",
    "gamma_deg_gt10",
    "beta_all",
    "beta_deg_le2",
    "beta_deg_3_10",
    "beta_deg_gt10",
    "dm_train_eval",
    "dm_valid_eval",
    "best_iteration",
    "elapsed_time",
]


def fmt(m, s, digits=4):
    if np.isnan(m):
        return "–"
    return f"{m:.{digits}f} ± {0 if np.isnan(s) else s:.{digits}f}"


def summarize(df, metrics):
    avail = [m for m in metrics if m in df.columns]
    g = df.groupby("config")
    stats = g[avail].agg(["mean", "std"])
    stats["n_seeds"] = g["seed"].nunique()
    order = [c for c in ORDER if c in stats.index] + [c for c in stats.index if c not in ORDER]
    return stats.loc[order]


def table(stats, metrics, digits=4):
    avail = [m for m in metrics if m in stats.columns.get_level_values(0)]
    head = "| config | seeds | " + " | ".join(avail) + " |"
    lines = [head, "|" + "---|" * (len(avail) + 2)]
    for cfg, row in stats.iterrows():
        cells = [
            fmt(row[(m, "mean")], row[(m, "std")], 1 if m == "MR" else digits) for m in avail
        ]
        n_seeds = int(row[("n_seeds", "")])
        lines.append(f"| {cfg} | {n_seeds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def delta_table(stats, metrics=("MRR", "H@1")):
    """Each ladder step vs its reference; alts vs full-3stage. '*' = |delta| > max(std of both rows)."""
    avail = [m for m in metrics if m in stats.columns.get_level_values(0)]
    lines = [
        "| config | vs | " + " | ".join(f"Δ{m}" for m in avail) + " |",
        "|" + "---|" * (len(avail) + 2),
    ]
    prev_of = {
        "B1": "B0",
        "+gate": "B1",
        "+ppr": "+gate",
        "stage1a-only": "+ppr",
        "stage1b-only": "+ppr",
        "full-3stage": "+ppr",
        "alt-joint": "full-3stage",
        "alt-serial": "full-3stage",
        "alt-gate": "full-3stage",
        "full-3stage_oof": "full-3stage",
        "full-3stage-oof": "full-3stage",
        "alt-gate_oof": "alt-gate",
        "alt-gate_bs2000": "alt-gate",
        "no-gnn_oof": "no-gnn",
        "only-ppr_oof": "only-ppr",
        "stage1a-only_gate": "alt-gate",
        "stage1b-only_gate_oof": "alt-gate_oof",
        "alt-gate_hybrid": "alt-gate_oof",
        "full-3stage_hybrid": "full-3stage_oof",
        "stage1a-only_hybrid": "stage1a-only_oof",
        "no-residual_hybrid": "no-residual",
    }
    for cfg in stats.index:
        ref = prev_of.get(cfg)
        if ref is None or ref not in stats.index:
            continue
        cells = []
        for m in avail:
            d = stats.loc[cfg, (m, "mean")] - stats.loc[ref, (m, "mean")]
            s1, s2 = stats.loc[cfg, (m, "std")], stats.loc[ref, (m, "std")]
            noise = float("nan") if (np.isnan(s1) and np.isnan(s2)) else np.nanmax([s1, s2])
            flag = "*" if np.isfinite(noise) and abs(d) > noise else ""
            cells.append("–" if np.isnan(d) else f"{d:+.4f}{flag}")
        lines.append(f"| {cfg} | {ref} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(args):
    df = pd.read_csv(args.results_csv)
    if args.dataset:
        df = df[df["dataset"] == args.dataset]
    if args.encoder:
        df = df[df["encoder"] == args.encoder]
    if df.empty:
        print("no rows")
        return
    # Backfill column aliases if reading older csv rows
    if "MRR_deg_3_10" not in df.columns and "MRR_deg_3to10" in df.columns:
        df["MRR_deg_3_10"] = df["MRR_deg_3to10"]
    for g_old, g_new in (("le2", "le2"), ("3to10", "3_10"), ("gt10", "gt10")):
        if f"H1_deg_{g_new}" not in df.columns and f"H@1_deg_{g_old}" in df.columns:
            df[f"H1_deg_{g_new}"] = df[f"H@1_deg_{g_old}"]
    if "elapsed_time" not in df.columns and "runtime_sec" in df.columns:
        df["elapsed_time"] = df["runtime_sec"]

    # one row per (config, seed, protocol, slice): keep the latest run if repeated
    df = df.drop_duplicates(["dataset", "config", "seed", "protocol", "slice"], keep="last")
    for protocol in ("sampled", "full"):
        for sl in SLICES:
            part = df[(df["protocol"] == protocol) & (df["slice"] == sl)]
            if part.empty:
                continue
            n = int(part["n_edges"].iloc[0])
            print(f"\n### protocol={protocol} slice={sl} (|E|={n}, queries={2 * n})\n")
            if n == 0:
                print("(empty slice)")
                continue
            st = summarize(part, METRICS + DEG_METRICS)
            print(table(st, METRICS))
            print()
            print(table(st, DEG_METRICS))
            print()
            print(delta_table(st, ("MRR", "H@1") + tuple(DEG_METRICS[:3])))
    diag = df[(df["protocol"] == "full") & (df["slice"] == "c4_overall")]
    print("\n### diagnostics at best checkpoint (gamma by degree, L_DM train vs valid)\n")
    st = summarize(diag, DIAG)
    print(table(st, DIAG, digits=3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_csv", default=str(DEFAULT_RESULTS_CSV))
    p.add_argument("--dataset", default="kegg50k")
    p.add_argument("--encoder", default=None)
    main(p.parse_args())
