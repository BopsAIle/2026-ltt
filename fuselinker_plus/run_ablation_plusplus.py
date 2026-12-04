"""Run and summarize the 5-Module (8 core configs) FuseLinker++ Ablation Study.

Modules & Configurations:
  0. Reference (Full FuseLinker++):
     - best (`best_full1vsall` on kegg50k; `alt-gate_hybrid_iter1b600` / `best_iter1b600` on hetionet_aligned & suppkg_v1)
  1. Module 1 — Input Views & Degree-Aware Gate:
     - ablation_no_deg_gate   : w/o Dynamic & Degree-Aware Input Gate (input_fusion=fixed, w=0.5, use_deg_gate=0)
     - ablation_no_freeze     : w/o LLM Table Freezing (no_freeze=True, freeze=False)
  2. Module 2 — Degree-Masked Structural Residual:
     - ablation_no_struct_emb : w/o Degree-Masked Structural Residual (use_struct_emb=0)
  3. Module 3 — Dual Graph Branches & Relation-Balanced Norm:
     - ablation_no_ppr        : w/o Global PPR Branch (use_ppr=0, R-GCN only)
     - ablation_no_rgcn       : w/o Multi-Relational R-GCN Branch (branch_mode=ppr_only, PPR only)
     - ablation_no_rel_balance: w/o Relation-Balanced Normalization (rel_balance_alpha=0.0)
  4. Module 4 — Branch Fusion Gate & Residual:
     - ablation_no_branch_gate: w/o Sigmoid Branch Gate beta & Residual (branch_fusion=mlp, residual=0)
  5. Module 5 — Stage 1A Alignment & Bilateral Cold-Start Inductive Loss:
     - ablation_no_cold_start : w/o Stage 1A Alignment & Bilateral Cold-Start Loss (stage2 only, lambda_cold=0, lambda_align_cold=0)
"""
from __future__ import annotations

import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
import torch

from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fevaluate
from fuselinker_plus.fl_common import DEFAULT_RESULTS_CSV, DEFAULT_RUNS_DIR
from fuselinker_plus.train import (
    FUSELINKER_PP_ABLATIONS,
    build_parser,
    main as train_main,
)

MODULE_SPECS = [
    ("Ref", "best", "Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2)"),
    ("M1: Input & Degree Gate", "ablation_no_deg_gate", "w/o Dynamic & Degree-Aware Gate (fixed 0.5, deg_gate=0)"),
    ("M1: Input & Degree Gate", "ablation_no_freeze", "w/o LLM Table Freezing (freeze=False)"),
    ("M2: Structural Residual", "ablation_no_struct_emb", "w/o Degree-Masked Structural Residual (struct_emb=0)"),
    ("M3: Dual Graph & Rel-Norm", "ablation_no_ppr", "w/o Global PPR Branch (Only R-GCN)"),
    ("M3: Dual Graph & Rel-Norm", "ablation_no_rgcn", "w/o Multi-Relational R-GCN Branch (Only PPR)"),
    ("M3: Dual Graph & Rel-Norm", "ablation_no_rel_balance", "w/o Relation-Balanced Norm (alpha_rel=0.0)"),
    ("M4: Branch Gate & Residual", "ablation_no_branch_gate", "w/o Sigmoid Branch Gate beta & Residual (MLP, res=0)"),
    ("M5: Cold-Start Inductive", "ablation_no_cold_loss", "w/o Bilateral Cold-Start Loss (Stage 1A kept, L_cold=L_align=0)"),
    ("M5: Cold-Start Inductive", "ablation_no_cold_start", "w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All L_main)"),
    ("M6: 3-Stage Training", "ablation_stage2_only", "Train Stage 2 Only (w/o Stage 1A & Stage 1B)"),
    ("M6: 3-Stage Training", "ablation_stage1b_only", "Train Stage 1B (L_mask) + Stage 2 (w/o Stage 1A L_CL)"),
    ("M6: 3-Stage Training", "ablation_stage1a_1b_mask", "Train Stage 1A (L_CL) + Stage 1B (L_mask) + Stage 2"),
    ("M6: 3-Stage Training", "ablation_joint", "Joint 1-Stage Training (L_CL + L_mask + L_Stage2 simultaneously)"),
]

REF_CONFIG_ALIASES = {
    "kegg50k": ("best_full1vsall", "best_iter1b300", "best"),
    "hetionet_aligned": ("best_iter1b600", "alt-gate_hybrid_iter1b600", "best"),
    "suppkg_v1": ("best_iter1b600", "alt-gate_hybrid_iter1b600", "best"),
    "primekg": ("best_iter1b600", "best"),
}


def has_completed_in_csv(df: pd.DataFrame, dataset: str, config: str, encoder: str, seed: int) -> bool:
    if df.empty:
        return False
    m = (
        (df["dataset"] == dataset)
        & (df["config"] == config)
        & (df["encoder"] == encoder)
        & (df["seed"] == seed)
        & (df["protocol"] == "full")
        & (df["slice"] == "c4_overall")
    )
    return bool(m.any())


def print_summary(results_csv: str, datasets: list[str], encoders: list[str]):
    if not os.path.isfile(results_csv):
        return
    df = pd.read_csv(results_csv)
    df = df.drop_duplicates(["dataset", "config", "encoder", "seed", "protocol", "slice"], keep="last")

    for dset in datasets:
        d_df = df[(df["dataset"] == dset) & (df["protocol"] == "full")]
        if d_df.empty:
            continue
        ref_aliases = REF_CONFIG_ALIASES.get(dset, ("best",))
        print(f"\n================================================================================")
        print(f" FUSELINKER++ 5-MODULE ABLATION SUMMARY — DATASET: {dset} (Protocol: full)")
        print(f"================================================================================")
        for enc in encoders:
            e_df = d_df[d_df["encoder"] == enc]
            if e_df.empty:
                continue
            print(f"\n### Dataset: `{dset}` | Encoder: `{enc}`")
            has_c2 = False
            c2_check = e_df[e_df["slice"] == "c2_one_seen"]
            if not c2_check.empty and c2_check["n_edges"].iloc[0] > 0:
                has_c2 = True

            if has_c2:
                print(
                    "| Module | Config | Description | Seeds | c4 MRR | ΔMRR | c4 H@1 | c4 H@10 | c1 MRR | c2 MRR (Inductive) |"
                )
                print("|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            else:
                print(
                    "| Module | Config | Description | Seeds | c4 MRR | ΔMRR | c4 H@1 | c4 H@3 | c4 H@10 | c4 MR |"
                )
                print("|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

            ref_mrr = None
            for mod_name, cfg_key, desc in MODULE_SPECS:
                if cfg_key == "best":
                    c4_rows = pd.DataFrame()
                    for alias in ref_aliases:
                        cand = e_df[(e_df["config"] == alias) & (e_df["slice"] == "c4_overall")]
                        if not cand.empty:
                            c4_rows = cand
                            cfg_used = alias
                            break
                else:
                    c4_rows = e_df[(e_df["config"] == cfg_key) & (e_df["slice"] == "c4_overall")]
                    cfg_used = cfg_key

                if c4_rows.empty:
                    continue

                n_seeds = c4_rows["seed"].nunique()
                mrr_m, mrr_s = c4_rows["MRR"].mean(), c4_rows["MRR"].std()
                h1_m, h1_s = c4_rows["H@1"].mean(), c4_rows["H@1"].std()
                h3_m, h3_s = c4_rows["H@3"].mean(), c4_rows["H@3"].std()
                h10_m, h10_s = c4_rows["H@10"].mean(), c4_rows["H@10"].std()
                mr_m, mr_s = c4_rows["MR"].mean(), c4_rows["MR"].std()

                if cfg_key == "best":
                    ref_mrr = mrr_m
                    delta_str = "—"
                elif ref_mrr is not None:
                    delta_str = f"{mrr_m - ref_mrr:+.4f}"
                else:
                    delta_str = "—"

                def _f(m, s, d=4):
                    if np.isnan(m):
                        return "–"
                    s_val = 0.0 if np.isnan(s) else s
                    return f"{m:.{d}f}±{s_val:.{d}f}"

                if has_c2:
                    c1_rows = e_df[(e_df["config"] == cfg_used) & (e_df["slice"] == "c1_train_seen")]
                    c2_rows = e_df[(e_df["config"] == cfg_used) & (e_df["slice"] == "c2_one_seen")]
                    c1_str = _f(c1_rows["MRR"].mean(), c1_rows["MRR"].std()) if not c1_rows.empty else "–"
                    c2_str = _f(c2_rows["MRR"].mean(), c2_rows["MRR"].std()) if not c2_rows.empty else "–"
                    print(
                        f"| {mod_name} | `{cfg_key}` | {desc} | {n_seeds} | {_f(mrr_m, mrr_s)} | {delta_str} | {_f(h1_m, h1_s)} | {_f(h10_m, h10_s)} | {c1_str} | {c2_str} |"
                    )
                else:
                    print(
                        f"| {mod_name} | `{cfg_key}` | {desc} | {n_seeds} | {_f(mrr_m, mrr_s)} | {delta_str} | {_f(h1_m, h1_s)} | {_f(h3_m, h3_s)} | {_f(h10_m, h10_s)} | {_f(mr_m, mr_s, 1)} |"
                    )


def main():
    p = argparse.ArgumentParser(description="Run FuseLinker++ 5-Module Ablation Study")
    p.add_argument("--datasets", default="kegg50k,hetionet_aligned")
    p.add_argument("--encoders", default="pubmedbert,bert,flant5")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--configs", default="best," + ",".join(FUSELINKER_PP_ABLATIONS))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--results_csv", default=str(DEFAULT_RESULTS_CSV))
    p.add_argument("--force", action="store_true", help="Re-run even if already present in results.csv")
    p.add_argument("--summary_only", action="store_true", help="Only print summary tables from results.csv")
    args = p.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    encoders = [x.strip() for x in args.encoders.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    configs = [x.strip() for x in args.configs.split(",") if x.strip()]

    if args.summary_only:
        print_summary(args.results_csv, datasets, encoders)
        return

    df_existing = pd.read_csv(args.results_csv) if os.path.isfile(args.results_csv) else pd.DataFrame()
    total_jobs = len(datasets) * len(encoders) * len(seeds) * len(configs)
    done_jobs = 0
    t0_all = time.time()

    for dset in datasets:
        # Clear memory cache when switching dataset to keep GPU VRAM clean
        fdata._KG_MEM_CACHE.clear()
        fevaluate._FULL_RANK_MASK_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for seed in seeds:
            for enc in encoders:
                for cfg in configs:
                    done_jobs += 1
                    cfg_in_csv = (
                        "best_full1vsall"
                        if (cfg == "best" and dset == "kegg50k")
                        else ("best_iter1b600" if cfg == "best" else cfg)
                    )
                    run_suffix_dir = (
                        "_full1vsall"
                        if (cfg == "best" and dset == "kegg50k")
                        else ("_iter1b600" if cfg == "best" else "")
                    )
                    run_dir = os.path.join(
                        DEFAULT_RUNS_DIR,
                        dset,
                        f"{cfg}_{enc}_rich",
                        f"seed{seed}{run_suffix_dir}",
                    )
                    if not args.force and (
                        os.path.isfile(os.path.join(run_dir, "test_results.json"))
                        or has_completed_in_csv(df_existing, dset, cfg_in_csv, enc, seed)
                    ):
                        print(
                            f"[{done_jobs}/{total_jobs}] SKIP {dset} | {cfg} | {enc} | seed={seed} (already done)",
                            flush=True,
                        )
                        continue

                    print(
                        f"\n[{done_jobs}/{total_jobs}] RUN {dset} | {cfg} | {enc} | seed={seed} "
                        f"(elapsed={(time.time() - t0_all)/60:.1f}m)",
                        flush=True,
                    )
                    cli_args = [
                        "--data", dset,
                        "--config", cfg,
                        "--encoder", enc,
                        "--seed", str(seed),
                        "--gpu", str(args.gpu),
                        "--results_csv", args.results_csv,
                        "--save_checkpoints", "0",
                    ]
                    if dset in ("hetionet_aligned", "suppkg_v1"):
                        cli_args += ["--protocols", "full", "--eval_batch_size", "1024"]
                    else:
                        cli_args += ["--protocols", "full", "--eval_batch_size", "1024"]

                    parser = build_parser()
                    train_args = parser.parse_args(cli_args)
                    train_main(train_args)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        print_summary(args.results_csv, [dset], encoders)

    print_summary(args.results_csv, datasets, encoders)


if __name__ == "__main__":
    main()
