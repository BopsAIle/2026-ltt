#!/usr/bin/env python3
"""Generate SLURM task manifests (TSV: task_id<TAB>command) for A100_EXPERIMENTS_TODO.md (commit b042897).

Every command uses `{PYTHON}` as placeholder (substituted by run_array.sbatch),
passes `--vram_frac 0` where applicable, and places base flags BEFORE ablation
override flags so argparse (last-wins) always honors ablation overrides.
"""
from __future__ import annotations

from pathlib import Path

SLURM_DIR = Path(__file__).resolve().parent
MANIFEST_DIR = SLURM_DIR / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

ENCODERS = ("pubmedbert", "bert", "flant5")
SEEDS = (42, 43, 44)
DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")
SMALL_DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1")

LITE_BASE = (
    "--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 "
    "--use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --vram_frac 0"
)
LITE_PRIMEKG_A100 = (
    "--rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 "
    "--stage2_epochs 4 --max_steps 0 --gnn_refresh_2 64 "
    "--batch_size 2048 --chunk_size 512 --eval_batch_size 256 "
    "--lr_sparse 3e-3 --cold_batch_cap 128 --valid_subset 0 --test_subset 0"
)
MOE_PRIMEKG_A100 = (
    "--rgcn_layers 2 --dim 384 --num_bases 24 "
    "--epochs 4 --max_steps 0 --gnn_refresh 32 "
    "--batch_size 2048 --chunk_size 256 --eval_batch_size 256 "
    "--path_steps 140 --path_batch_size 128 --valid_subset 0 --test_subset 0 --vram_frac 0"
)
MOE_CKPT_PREFIX = {
    "kegg50k": "kegg50k",
    "hetionet_aligned": "hetionet",
    "suppkg_v1": "suppkg",
    "primekg": "primekg",
}


def write_manifest(filename: str, rows: list[tuple[str, str]]) -> None:
    seen = set()
    for tid, _ in rows:
        assert tid not in seen, f"Duplicate task_id: {tid}"
        assert "\t" not in tid and "\n" not in tid
        seen.add(tid)
    path = MANIFEST_DIR / filename
    with open(path, "w") as f:
        for tid, cmd in rows:
            f.write(f"{tid}\t{cmd}\n")
    print(f"  {filename:32s}: {len(rows):3d} tasks -> {path}")


def build_wave0_p0() -> list[tuple[str, str]]:
    """P0.1 (PrismLink), P0.2 (FL-MoE), P0.3 (PrismLink-Lite) on PrimeKG — 27 tasks (keeps 107121 valid)."""
    rows: list[tuple[str, str]] = []

    # P0.1: PrismLink (fuselinker_v2) — 9 tasks
    for enc in ENCODERS:
        for s in SEEDS:
            tid = f"p01_v2_primekg_{enc}_s{s}"
            sampled = " --eval_sampled 1" if enc == "pubmedbert" else ""
            cmd = (
                f"{{PYTHON}} -m fuselinker_v2.train "
                f"--data primekg --encoder {enc} --seed {s} "
                f"--rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 "
                f"--stage2_epochs 4 --max_steps 0 "
                f"--gnn_refresh_1b 16 --gnn_refresh_2 64 "
                f"--batch_size 2048 --chunk_size 512 --eval_batch_size 256 "
                f"--valid_subset 0 --test_subset 0 --eval_slot 1{sampled} "
                f"--vram_frac 0 --save_checkpoint 1 --save_ranks 1 "
                f"--tag _a100_2l_ep4_full"
            )
            rows.append((tid, cmd))

    # P0.2: FuseLinker-MoE (fuselinker_moe) — 9 tasks
    for enc in ENCODERS:
        for s in SEEDS:
            tid = f"p02_moe_primekg_{enc}_s{s}"
            ckpt = f"fuselinker_moe/out/ckpts/primekg_{enc}_s{s}_a100_2l_ep4.pt"
            sampled = " --eval_sampled 1" if enc == "pubmedbert" else ""
            cmd = (
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data primekg --encoder {enc} --seed {s} "
                f"{MOE_PRIMEKG_A100} --save_ranks 1{sampled} "
                f"--save_ckpt {ckpt} --tag _a100_2l_ep4_full"
            )
            rows.append((tid, cmd))

    # P0.3: PrismLink-Lite (prismlink_lite) — 9 tasks
    for enc in ENCODERS:
        for s in SEEDS:
            tid = f"p03_lite_primekg_{enc}_s{s}"
            sampled = " --eval_sampled 1" if enc == "pubmedbert" else ""
            cmd = (
                f"{{PYTHON}} -m prismlink_lite.train {LITE_BASE} "
                f"--data primekg --encoder {enc} --seed {s} "
                f"{LITE_PRIMEKG_A100} --eval_slot 1{sampled} "
                f"--save_checkpoint 1 --save_ranks 1 --tag _a100_2l_ep4_full"
            )
            rows.append((tid, cmd))

    return rows


def build_wave0b_p0_extra() -> list[tuple[str, str]]:
    """P0.2b (FL-MoE short-budget s43/44) + P0.5 (PrismLink - Stage-1B on SuppKG & PrimeKG) — 16 tasks."""
    rows: list[tuple[str, str]] = []

    # P0.2b: 600 steps (3 encoders x seeds 43, 44 = 6 tasks)
    for enc in ENCODERS:
        for s in (43, 44):
            tid = f"p02b_moe_primekg_b600_{enc}_s{s}"
            cmd = (
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data primekg --encoder {enc} --seed {s} "
                f"--max_steps 600 --batch_size 2048 --chunk_size 256 --eval_batch_size 256 "
                f"--path_batch_size 128 --lr_sparse 3e-3 --lr_neural 2e-3 --gnn_refresh 64 "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 --save_ranks 1 "
                f"--tag _v4_b600_full"
            )
            rows.append((tid, cmd))

    # P0.2b: 1,200 steps (bert, flant5 x seeds 43, 44 = 4 tasks)
    for enc in ("bert", "flant5"):
        for s in (43, 44):
            tid = f"p02b_moe_primekg_b1200_{enc}_s{s}"
            cmd = (
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data primekg --encoder {enc} --seed {s} "
                f"--max_steps 1200 --batch_size 2048 --chunk_size 256 --eval_batch_size 256 "
                f"--path_batch_size 128 --lr_sparse 3e-3 --lr_neural 2e-3 --gnn_refresh 64 "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 --save_ranks 1 "
                f"--tag _v4_b1200_full"
            )
            rows.append((tid, cmd))

    # P0.5: PrismLink - Stage-1B (abl_no_1b) on SuppKG (3 seeds) & PrimeKG (3 seeds) = 6 tasks
    for s in SEEDS:
        tid = f"p05_v2_suppkg_no1b_s{s}"
        cmd = (
            f"{{PYTHON}} -m fuselinker_v2.train "
            f"--data suppkg_v1 --encoder pubmedbert --seed {s} "
            f"--stage1b_epochs 0 --valid_subset 0 --test_subset 0 "
            f"--vram_frac 0 --save_ranks 1 --tag _a100_abl_no1b"
        )
        rows.append((tid, cmd))

    for s in SEEDS:
        tid = f"p05_v2_primekg_no1b_s{s}"
        cmd = (
            f"{{PYTHON}} -m fuselinker_v2.train "
            f"--data primekg --encoder pubmedbert --seed {s} "
            f"--stage1b_epochs 0 --rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 "
            f"--stage2_epochs 4 --max_steps 0 --gnn_refresh_2 64 "
            f"--batch_size 2048 --chunk_size 512 --eval_batch_size 256 "
            f"--valid_subset 0 --test_subset 0 --eval_slot 1 "
            f"--vram_frac 0 --save_ranks 1 --tag _a100_2l_ep4_abl_no1b"
        )
        rows.append((tid, cmd))

    return rows


def build_wave04_p04() -> list[tuple[str, str]]:
    """P0.4: KLaR (b600, b1200, ep4; 3 enc x 3 seeds = 27) + Original FuseLinker B0 (9) on PrimeKG — 36 tasks."""
    rows: list[tuple[str, str]] = []

    for budget in ("b600", "b1200", "ep4"):
        for enc in ENCODERS:
            for s in SEEDS:
                tid = f"p04_klar_primekg_{budget}_{enc}_s{s}"
                cmd = (
                    f"{{PYTHON}} slurm_a100/run_klar_primekg.py "
                    f"--encoder {enc} --seed {s} --budget {budget} "
                    f"--valid_subset 0 --test_subset 0 --eval_batch_size 1024 "
                    f"--tag _a100_full"
                )
                rows.append((tid, cmd))

    for enc in ENCODERS:
        for s in SEEDS:
            tid = f"p04_b0_primekg_{enc}_s{s}"
            cmd = (
                f"{{PYTHON}} case-study/primekg/scripts/train_b0_primekg.py "
                f"--config B0 --data primekg --encoder {enc} --seed {s} "
                f"--num_hidden_layers 2 --n_hidden 384 --num_bases 24 "
                f"--iterations_stage2 4000 --evaluate_every 500 "
                f"--eval_batch_size 256 --max_test_eval 0 "
                f"--protocols sampled,full --save_checkpoints 1 "
                f"--run_suffix _a100_2l_full"
            )
            rows.append((tid, cmd))

    return rows


def build_wave3a_smallkg_bench() -> list[tuple[str, str]]:
    """5-in-1 fast wave on KEGG50k, Hetionet, SuppKG (40 tasks):
    - 27 tasks: PrismLink-Lite (_cs), PrismLink v2 (_a100_full), FL-MoE (ckpts + ranks + sampled-100 + VRAM/Time)
    -  9 tasks: KLaR (ckpts + ranks + sampled-100 + standardized softmax AUC/AURC!)
    -  4 tasks: FuseLinker orig B0 missing seeds 43,44 on Hetionet & SuppKG (sampled-100 3-seed parity!)
    """
    rows: list[tuple[str, str]] = []

    for ds in SMALL_DATASETS:
        # PrismLink-Lite (tag=_cs matches analyze.py, eval_auc_aurc.py, confirm.py!)
        for s in SEEDS:
            tid = f"w3a_lite_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} -m prismlink_lite.train {LITE_BASE} "
                f"--data {ds} --encoder pubmedbert --seed {s} "
                f"--valid_subset 0 --test_subset 0 --eval_slot 1 --eval_sampled 1 "
                f"--save_checkpoint 1 --save_ranks 1 --tag _cs"
            )
            rows.append((tid, cmd))

        # PrismLink v2
        for s in SEEDS:
            tid = f"w3a_v2_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} -m fuselinker_v2.train "
                f"--data {ds} --encoder pubmedbert --seed {s} "
                f"--valid_subset 0 --test_subset 0 --eval_slot 1 --eval_sampled 1 "
                f"--vram_frac 0 --save_checkpoint 1 --save_ranks 1 --tag _a100_full"
            )
            rows.append((tid, cmd))

        # FL-MoE (ckpt path matches run_kegg2026.py / run_hetionet_cs8.py / run_kegg_extra.py!)
        pref = MOE_CKPT_PREFIX[ds]
        for s in SEEDS:
            tid = f"w3a_moe_{ds}_s{s}"
            ckpt = f"fuselinker_moe/out/ckpts/{pref}_pubmedbert_s{s}.pt"
            cmd = (
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data {ds} --encoder pubmedbert --seed {s} "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 "
                f"--save_ranks 1 --eval_sampled 1 --save_ckpt {ckpt} --tag _a100_full"
            )
            rows.append((tid, cmd))

        # KLaR (ckpts + ranks + sampled-100 + standardized softmax AUC/PR_1:100/AURC)
        for s in SEEDS:
            tid = f"w3a_klar_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} slurm_a100/run_klar_smallkg.py "
                f"--data {ds} --encoder pubmedbert --seed {s} --tag _a100"
            )
            rows.append((tid, cmd))

    # FuseLinker original B0: fill missing seeds 43, 44 for sampled-100 parity (P4.2) on Hetionet & SuppKG
    for ds in ("hetionet_aligned", "suppkg_v1"):
        for s in (43, 44):
            tid = f"w3a_b0_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} -m fuselinker_plus.train "
                f"--config B0 --data {ds} --encoder pubmedbert --seed {s} "
                f"--protocols sampled,full --run_suffix _a100_sampled"
            )
            rows.append((tid, cmd))

    return rows


def build_wave3b_auc_bench_stats() -> list[tuple[str, str]]:
    """P3.3 (All-4-KG Lite AUC + PrimeKG MoE AUC + Standardized Softmax KGE/PrismLink)
    + P4.1 (Lite analyze with SuppKG + A100 efficiency summary) + P4.3 (Paired stat test) — 9 tasks.
    """
    return [
        (
            "p33_lite_auc_all4",
            "{PYTHON} -m prismlink_lite.eval_auc_aurc "
            "--datasets kegg50k,hetionet_aligned,suppkg_v1,primekg "
            "--seeds 42,43,44 --encoder pubmedbert --tag _cs --batch_size 256 "
            "--out prismlink_lite/results/auc_aurc_lite.json",
        ),
        (
            "p33_moe_auc_primekg",
            "{PYTHON} -m fuselinker_moe.eval_auc_aurc "
            "--ckpts "
            "fuselinker_moe/out/ckpts/primekg_pubmedbert_s42_a100_2l_ep4.pt "
            "fuselinker_moe/out/ckpts/primekg_pubmedbert_s43_a100_2l_ep4.pt "
            "fuselinker_moe/out/ckpts/primekg_pubmedbert_s44_a100_2l_ep4.pt "
            "--batch_size 256 --out fuselinker_moe/results/auc_aurc_primekg.json",
        ),
        (
            "p33_std_softmax_kegg",
            "{PYTHON} slurm_a100/eval_softmax_auc_all.py --part kge_kegg --seeds 42,43,44",
        ),
        (
            "p33_std_softmax_het",
            "{PYTHON} slurm_a100/eval_softmax_auc_all.py --part kge_het --seeds 42,43,44",
        ),
        (
            "p33_std_softmax_supp",
            "{PYTHON} slurm_a100/eval_softmax_auc_all.py --part kge_supp --seeds 42,43,44",
        ),
        (
            "p33_std_softmax_prismlink",
            "{PYTHON} slurm_a100/eval_softmax_auc_all.py --part prismlink --seeds 42,43,44",
        ),
        (
            "p41_lite_analyze_all",
            "{PYTHON} -m prismlink_lite.analyze",
        ),
        (
            "p41_a100_efficiency_summary",
            "{PYTHON} slurm_a100/summarize_a100_efficiency.py",
        ),
        (
            "p43_paired_stat_prelim",
            "{PYTHON} slurm_a100/paired_stat_test.py",
        ),
    ]


def build_wave1_p1() -> list[tuple[str, str]]:
    """P1.1 (6) + P1.2 (24) + P1.3 full (50) — 80 tasks total."""
    rows: list[tuple[str, str]] = []

    # P1.1: RGCN & TransR on PrimeKG (4 epochs, dim=384, full valid/test) — 6 tasks
    for model in ("RGCN", "TransR"):
        for s in SEEDS:
            tid = f"p11_primekg_{model}_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_kge "
                f"--data primekg --model {model} --dim 384 --lr 3e-3 --reg 0.0 "
                f"--seed {s} --max_epochs 4 --eval_every 1 --patience 2 "
                f"--batch 2048 --valid_subset 0 --test_subset 0 "
                f"--save_ranks --tag _a100_d384_ep4_full"
            )
            rows.append((tid, cmd))

    # P1.2: 8 remaining KGE models on PrimeKG (dim=384, 4 epochs, full valid/test) — 24 tasks
    for model in ("DistMult", "ComplEx", "Analogy", "TransE", "RotatE", "ProjE", "ConvE", "RESCAL"):
        for s in SEEDS:
            tid = f"p12_primekg_{model}_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_kge "
                f"--data primekg --model {model} --dim 384 --lr 3e-3 --reg 0.0 "
                f"--seed {s} --max_epochs 4 --eval_every 1 --patience 2 "
                f"--batch 2048 --valid_subset 0 --test_subset 0 "
                f"--save_ranks --tag _a100_d384_ep4_full"
            )
            rows.append((tid, cmd))

    # P1.2b: Bilinear PrimeKG (lr=1e-3, reg=1e-2) check on s42 -> auto-run s43,44 if valid improves — 4 tasks
    for model in ("DistMult", "ComplEx", "Analogy", "RESCAL"):
        rows.append((
            f"p12b_primekg_{model}_reg1e2_sweep",
            f"{{PYTHON}} slurm_a100/run_primekg_bilinear_sweep.py --model {model}",
        ))

    # P1.3a: RGCN on Hetionet & SuppKG (dim=400, batch=2048, valid_subset=0; lr sweep -> 3 seeds) — 2 compound tasks
    for ds in ("hetionet_aligned", "suppkg_v1"):
        tid = f"p13a_{ds}_RGCN_d400_sweep"
        cmd = f"{{PYTHON}} slurm_a100/run_rgcn_sweep.py --data {ds}"
        rows.append((tid, cmd))

    # P1.3b: ConvE dim=400 on KEGG50k, Hetionet, SuppKG (3 seeds) — 9 tasks
    conve_lr = {"kegg50k": "3e-3", "hetionet_aligned": "3e-3", "suppkg_v1": "1e-3"}
    for ds, lr in conve_lr.items():
        for s in SEEDS:
            tid = f"p13b_{ds}_ConvE_d400_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_kge "
                f"--data {ds} --model ConvE --dim 400 --lr {lr} --reg 0.0 "
                f"--seed {s} --valid_subset 0 --save_ranks --tag _a100_d400"
            )
            rows.append((tid, cmd))

    # P1.3c: Top-5 KGE/GNN on KEGG50k at dim=512 (3 seeds) — 15 tasks
    for model in ("RGCN", "ComplEx", "DistMult", "Analogy", "RotatE"):
        for s in SEEDS:
            tid = f"p13c_kegg50k_{model}_d512_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_kge "
                f"--data kegg50k --model {model} --dim 512 --lr 3e-3 --reg 1e-2 "
                f"--seed {s} --valid_subset 0 --save_ranks --tag _a100_d512"
            )
            rows.append((tid, cmd))

    # P1.3d (NEW from b042897): Lift remaining dim=200 caps to dim=400 + 3-seed KEGG50k RGCN d400 — 24 tasks
    d400_missing = [
        # Hetionet (4 models x 3 seeds = 12)
        ("hetionet_aligned", "ProjE",  "1e-3", "0.0"),
        ("hetionet_aligned", "RESCAL", "3e-3", "1e-2"),
        ("hetionet_aligned", "TransE", "1e-3", "0.0"),
        ("hetionet_aligned", "TransR", "1e-3", "0.0"),
        # SuppKG (2 models x 3 seeds = 6; RESCAL & TransE already ran at d400)
        ("suppkg_v1",        "ProjE",  "1e-3", "0.0"),
        ("suppkg_v1",        "TransR", "3e-3", "0.0"),
        # KEGG50k (ProjE d400 + RGCN d400 3 seeds = 6)
        ("kegg50k",          "ProjE",  "3e-3", "0.0"),
        ("kegg50k",          "RGCN",   "3e-3", "0.0"),
    ]
    for ds, model, lr, reg in d400_missing:
        for s in SEEDS:
            tid = f"p13d_{ds}_{model}_d400_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_kge "
                f"--data {ds} --model {model} --dim 400 --lr {lr} --reg {reg} "
                f"--seed {s} --valid_subset 0 --save_ranks --tag _a100_d400"
            )
            rows.append((tid, cmd))

    return rows


def build_wave14_p14_redgnn() -> list[tuple[str, str]]:
    """P1.4: Modern Path-Based GNN baseline (RED-GNN) across all 4 KGs x 3 seeds + final paired stat test — 13 tasks."""
    rows: list[tuple[str, str]] = []
    for ds in DATASETS:
        for s in SEEDS:
            tid = f"p14_redgnn_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} -m baselines_kge.run_redgnn "
                f"--data {ds} --seed {s} --save_ranks --tag _a100_p14"
            )
            rows.append((tid, cmd))
    rows.append(("p43_paired_stat_final", "{PYTHON} slurm_a100/paired_stat_test.py"))
    return rows


def build_wave2_p2() -> list[tuple[str, str]]:
    """P2.1 (PrismLink-Lite uniform) & P2.2 (FL-MoE TRULY uniform incl. training hyperparams) — 36 tasks."""
    rows: list[tuple[str, str]] = []

    # P2.1: PrismLink-Lite uniform — 4 ds x 2 cplx_id x 3 seeds = 24 tasks
    for ds in DATASETS:
        extra = (
            " --stage2_epochs 4 --max_steps 0 --gnn_refresh_2 64 "
            "--batch_size 2048 --chunk_size 512 --eval_batch_size 256 "
            "--lr_sparse 3e-3 --cold_batch_cap 128"
            if ds == "primekg"
            else ""
        )
        for cid in (0, 1):
            for s in SEEDS:
                tid = f"p21_lite_uniform_{ds}_cid{cid}_s{s}"
                cmd = (
                    f"{{PYTHON}} -m prismlink_lite.train {LITE_BASE} "
                    f"--data {ds} --encoder pubmedbert --seed {s} "
                    f"--rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 "
                    f"--use_cplx_id {cid}{extra} "
                    f"--valid_subset 0 --test_subset 0 --eval_slot 1 "
                    f"--save_checkpoint 0 --save_ranks 1 --tag _a100_uniform_cid{cid}"
                )
                rows.append((tid, cmd))

    # P2.2: FuseLinker-MoE TRULY uniform (fixed arch + fixed training hyperparams per b042897) — 12 tasks
    for ds in DATASETS:
        extra = " --epochs 4 --max_steps 0 --chunk_size 256 --eval_batch_size 256 --path_batch_size 128" if ds == "primekg" else ""
        for s in SEEDS:
            tid = f"p22_moe_uniform_{ds}_s{s}"
            cmd = (
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data {ds} --encoder pubmedbert --seed {s} "
                f"--rgcn_layers 2 --dim 384 --num_bases 24 "
                f"--batch_size 2048 --lr_sparse 1.2e-3 --lr_neural 1.2e-3 "
                f"--lambda_cold 0.30 --path_steps 140 --gnn_refresh 32{extra} "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 --save_ranks 1 "
                f"--tag _a100_uniform"
            )
            rows.append((tid, cmd))

    return rows


def build_wave34_p34_casestudies() -> list[tuple[str, str]]:
    """P3.4: Multi-encoder (BERT, Flan-T5) + Learned rivals for Lite CS9/CS10 + FL-MoE CS + Legacy CS4/CS5 (30 tasks)."""
    rows: list[tuple[str, str]] = []

    # Multi-encoder checkpoints for BERT & Flan-T5: KEGG50k (Lite + FL-MoE = 12) + Hetionet (FL-MoE = 6) = 18 tasks
    for enc in ("bert", "flant5"):
        for s in SEEDS:
            rows.append((
                f"p34_ckpt_lite_kegg_{enc}_s{s}",
                f"{{PYTHON}} -m prismlink_lite.train {LITE_BASE} "
                f"--data kegg50k --encoder {enc} --seed {s} "
                f"--valid_subset 0 --test_subset 0 --eval_slot 1 "
                f"--save_checkpoint 1 --save_ranks 1 --tag _cs",
            ))
            rows.append((
                f"p34_ckpt_moe_kegg_{enc}_s{s}",
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data kegg50k --encoder {enc} --seed {s} "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 "
                f"--save_ranks 1 --save_ckpt fuselinker_moe/out/ckpts/kegg50k_{enc}_s{s}.pt "
                f"--tag _a100_full",
            ))
            rows.append((
                f"p34_ckpt_moe_het_{enc}_s{s}",
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data hetionet_aligned --encoder {enc} --seed {s} "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 "
                f"--save_ranks 1 --save_ckpt fuselinker_moe/out/ckpts/hetionet_{enc}_s{s}.pt "
                f"--tag _a100_full",
            ))

    # Learned rivals (RGCN, ComplEx, KLaR, FL-MoE, PrismLink) + multi-encoder on Lite CS9 & CS10
    rows.append((
        "p34_lite_cs_learned_rivals",
        "{PYTHON} slurm_a100/run_lite_cs_learned_rivals.py "
        "--dataset kegg50k --rels DRUG_TARGET_GENE,DISEASE_GENE "
        "--encoders pubmedbert,bert,flant5 --seeds 42,43,44",
    ))
    rows.append((
        "p34_lite_cs9_confirm",
        "{PYTHON} case-study/lite_cs/scripts/confirm.py kegg50k test DRUG_TARGET_GENE --seeds=42,43,44",
    ))
    rows.append((
        "p34_lite_cs10_confirm",
        "{PYTHON} case-study/lite_cs/scripts/confirm.py kegg50k test DISEASE_GENE --seeds=42,43,44",
    ))

    # FL-MoE Case Studies across all 3 encoders (KEGG 2020->2026 & Hetionet CS8) + KEGG extra
    for enc in ENCODERS:
        rows.append((
            f"p34_moe_kegg2026_{enc}",
            f"{{PYTHON}} fuselinker_moe/case_studies/run_kegg2026.py --encoder {enc} --vram_frac 0",
        ))
        rows.append((
            f"p34_moe_hetionet_cs8_{enc}",
            f"{{PYTHON}} fuselinker_moe/case_studies/run_hetionet_cs8.py --encoder {enc} --vram_frac 0",
        ))
    rows.append((
        "p34_moe_kegg_extra",
        "{PYTHON} fuselinker_moe/case_studies/run_kegg_extra.py --vram_frac 0",
    ))

    # Legacy Case Studies re-run on modern A100 checkpoints (PrismLink, FL-MoE, PrismLink-Lite)
    rows.append((
        "p34_legacy_hetionet_cs4",
        "{PYTHON} slurm_a100/run_legacy_cs_a100.py --part hetionet_cs4 --seeds 42,43,44",
    ))
    rows.append((
        "p34_legacy_primekg_cs5",
        "{PYTHON} slurm_a100/run_legacy_cs_a100.py --part primekg_cs5 --seeds 42,43,44",
    ))
    return rows


def build_wave4_p3_lite_abl() -> list[tuple[str, str]]:
    """P3.1: PrismLink-Lite Ablation (Het s43-44, SuppKG 3s, PrimeKG 3s) + Leave-one-channel-out (4 KG, 3s) — 148 tasks."""
    abl = [
        ("nocal", "--pair_calib 0"),
        ("nognn", "--rgcn_layers 0"),
        ("nooof", "--use_oof_stage1 0"),
        ("nocold", "--lambda_cold_q 0 --lambda_cold_a 0"),
        ("notext", "--channels 2,5,8"),
        ("fixblend", "--fixed_blend 1.0"),
        ("noptype", "--use_ptype 0"),
        ("no1a", "--stage1a_steps 0"),
        ("nopair", "--use_struct_pairwise 0"),
        ("norotate", "--use_rotate 0"),
        ("noeid", "--use_e_id 0"),
    ]
    ch = [
        ("ch_no2", "--channels 5,8,9,10"),
        ("ch_no5", "--channels 2,8,9,10"),
        ("ch_no8", "--channels 2,5,9,10"),
        ("ch_no9", "--channels 2,5,8,10"),
        ("ch_no10", "--channels 2,5,8,9"),
    ]
    base_no_save = f"{LITE_BASE} --save_ranks 0 --save_checkpoint 0"
    rows: list[tuple[str, str]] = []

    for v, flags in abl:
        for s in (43, 44):
            rows.append((
                f"p31_lite_het_{v}_s{s}",
                f"{{PYTHON}} -m prismlink_lite.train {base_no_save} "
                f"--data hetionet_aligned --encoder pubmedbert --seed {s} {flags} --tag _abl_{v}",
            ))

    for v, flags in abl:
        for s in SEEDS:
            rows.append((
                f"p31_lite_suppkg_{v}_s{s}",
                f"{{PYTHON}} -m prismlink_lite.train {base_no_save} "
                f"--data suppkg_v1 --encoder pubmedbert --seed {s} "
                f"--valid_subset 0 --test_subset 0 {flags} --tag _abl_{v}",
            ))

    for ds in SMALL_DATASETS:
        for v, flags in ch:
            for s in SEEDS:
                rows.append((
                    f"p31_lite_{ds}_{v}_s{s}",
                    f"{{PYTHON}} -m prismlink_lite.train {base_no_save} "
                    f"--data {ds} --encoder pubmedbert --seed {s} {flags} --tag _a100_abl_{v}",
                ))

    for v, flags in abl:
        for s in SEEDS:
            rows.append((
                f"p31_lite_primekg_{v}_s{s}",
                f"{{PYTHON}} -m prismlink_lite.train {base_no_save} "
                f"--data primekg --encoder pubmedbert --seed {s} "
                f"{LITE_PRIMEKG_A100} {flags} --tag _a100_abl_{v}",
            ))

    for v, flags in ch:
        for s in SEEDS:
            rows.append((
                f"p31_lite_primekg_{v}_s{s}",
                f"{{PYTHON}} -m prismlink_lite.train {base_no_save} "
                f"--data primekg --encoder pubmedbert --seed {s} "
                f"{LITE_PRIMEKG_A100} {flags} --tag _a100_abl_{v}",
            ))

    return rows


def build_wave5_p3_moe_abl() -> list[tuple[str, str]]:
    """P3.2: FuseLinker-MoE Ablation (KEGG/Het s43-44 + SuppKG 3s + PrimeKG 3s) — 102 tasks."""
    moe_abl = [
        ("no_path", "--use_path_expert 0"),
        ("no_path_cal", "--path_steps 0"),
        ("no_rotate", "--use_rotate_expert 0"),
        ("no_ind", "--use_ind_expert 0"),
        ("fixed_router", "--fixed_router 1"),
        ("no_oof", "--use_oof 0"),
        ("no_cold", "--lambda_cold 0.0"),
        ("no_gnn", "--rgcn_layers 0"),
        ("no_ptype", "--use_ptype 0"),
        ("no_hom_imp", "--homolog_impute 0"),
    ]
    rows: list[tuple[str, str]] = []

    for v in ("no_cold", "no_hom_imp"):
        flags = dict(moe_abl)[v]
        rows.append((
            f"p32_moe_kegg50k_{v}_s42",
            f"{{PYTHON}} -m fuselinker_moe.train "
            f"--data kegg50k --encoder pubmedbert --seed 42 --vram_frac 0 --save_ranks 0 "
            f"{flags} --tag _v4_abl_{v}",
        ))

    for ds in ("kegg50k", "hetionet_aligned"):
        for v, flags in moe_abl:
            for s in (43, 44):
                rows.append((
                    f"p32_moe_{ds}_{v}_s{s}",
                    f"{{PYTHON}} -m fuselinker_moe.train "
                    f"--data {ds} --encoder pubmedbert --seed {s} --vram_frac 0 --save_ranks 0 "
                    f"{flags} --tag _v4_abl_{v}",
                ))

    for v, flags in moe_abl:
        for s in SEEDS:
            rows.append((
                f"p32_moe_suppkg_{v}_s{s}",
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data suppkg_v1 --encoder pubmedbert --seed {s} "
                f"--valid_subset 0 --test_subset 0 --vram_frac 0 --save_ranks 0 "
                f"{flags} --tag _v4_abl_{v}",
            ))

    for v, flags in moe_abl:
        for s in SEEDS:
            rows.append((
                f"p32_moe_primekg_{v}_s{s}",
                f"{{PYTHON}} -m fuselinker_moe.train "
                f"--data primekg --encoder pubmedbert --seed {s} "
                f"{MOE_PRIMEKG_A100} --save_ranks 0 {flags} --tag _a100_abl_{v}",
            ))

    return rows


def main() -> None:
    print("Generating SLURM manifests for A100_EXPERIMENTS_TODO.md (b042897):")
    waves = [
        ("wave0_p0_primekg.tsv",       build_wave0_p0()),
        ("wave0b_p0_extra.tsv",        build_wave0b_p0_extra()),
        ("wave04_p04_klar_b0.tsv",     build_wave04_p04()),
        ("wave3a_smallkg_bench.tsv",   build_wave3a_smallkg_bench()),
        ("wave3b_auc_bench_stats.tsv", build_wave3b_auc_bench_stats()),
        ("wave1_p1_baselines.tsv",     build_wave1_p1()),
        ("wave14_p14_redgnn.tsv",      build_wave14_p14_redgnn()),
        ("wave2_p2_uniform.tsv",       build_wave2_p2()),
        ("wave34_p34_casestudies.tsv", build_wave34_p34_casestudies()),
        ("wave4_p3_lite_abl.tsv",      build_wave4_p3_lite_abl()),
        ("wave5_p3_moe_abl.tsv",       build_wave5_p3_moe_abl()),
    ]
    total = 0
    for fn, rows in waves:
        write_manifest(fn, rows)
        total += len(rows)
    print(f"Total SLURM array tasks generated: {total}")


if __name__ == "__main__":
    main()
