#!/usr/bin/env bash
# run_six_experiments.sh: Execute the 6 prioritized experiments for FuseLinker+
# Usage:
#   ./run_six_experiments.sh [exp1|exp2|exp3|exp4|exp5|exp6|all] [gpu_id]
set -euo pipefail

export DGLBACKEND="pytorch"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/FuseLinker2026/.venv/bin/python"
RESULTS_CSV="${ROOT_DIR}/fuselinker_plus/results/results.csv"

EXP_TARGET="${1:-all}"
GPU="${2:-0}"

echo "======================================================================"
echo "RUNNING FUSELINKER+ EXPERIMENTS: Target=${EXP_TARGET} | GPU=${GPU}"
echo "======================================================================"

check_exists() {
    local dset="$1"
    local cfg="$2"
    local enc="$3"
    local seed="$4"
    "${PYTHON}" -c "
import pandas as pd, sys
try:
    df = pd.read_csv('${RESULTS_CSV}')
    exists = ((df['dataset'] == sys.argv[1]) & 
              (df['config'] == sys.argv[2]) & 
              (df['encoder'] == sys.argv[3]) & 
              (df['seed'] == int(sys.argv[4]))).any()
    sys.exit(0 if exists else 1)
except Exception:
    sys.exit(1)
" "${dset}" "${cfg}" "${enc}" "${seed}"
}

# =====================================================================
# EXPERIMENT 1: Critical Debunking & Shortcut Elimination (OOF & Freeze)
# =====================================================================
run_exp1() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 1: Shortcut Elimination (no-gnn_oof, only-ppr_oof, freeze)"
    echo "======================================================================"
    local dset="kegg50k"
    local encoders=("pubmedbert" "bert" "flant5")
    local cfgs=("no-gnn_oof" "only-ppr_oof")

    for enc in "${encoders[@]}"; do
        for cfg in "${cfgs[@]}"; do
            if check_exists "${dset}" "${cfg}" "${enc}" 42; then
                echo ">>> [Exp1] ${dset} | ${enc} | ${cfg} | seed 42 -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Exp1] Running ${dset} | ${enc} | ${cfg} | seed 42..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "${dset}" \
                --encoder "${enc}" \
                --config "${cfg}" \
                --seed 42 \
                --gpu "${GPU}" \
                --graph_batch_size 250 \
                --iterations_stage2 3500
        done

        # Also test freeze variant of no-gnn and only-ppr to verify shortcut collapse
        for base_cfg in "no-gnn" "only-ppr"; do
            local frz_cfg="${base_cfg}_freeze"
            if check_exists "${dset}" "${frz_cfg}" "${enc}" 42; then
                echo ">>> [Exp1] ${dset} | ${enc} | ${frz_cfg} | seed 42 -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Exp1] Running ${dset} | ${enc} | ${frz_cfg} (freeze=True) | seed 42..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "${dset}" \
                --encoder "${enc}" \
                --config "${base_cfg}" \
                --run_suffix "_freeze" \
                --freeze \
                --seed 42 \
                --gpu "${GPU}" \
                --graph_batch_size 250 \
                --iterations_stage2 3500
        done
    done
}

# =====================================================================
# EXPERIMENT 2: Batch Size Alignment for suppkg_v1 PubMedBERT (bs=2000)
# =====================================================================
run_exp2() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 2: Batch Size Alignment for suppkg_v1 PubMedBERT (bs=2000)"
    echo "======================================================================"
    local dset="suppkg_v1"
    local enc="pubmedbert"
    local cfgs=("B0" "B1" "+gate" "+ppr" "stage1a-only" "stage1b-only")

    for cfg in "${cfgs[@]}"; do
        local cfg_bs="${cfg}_bs2000"
        if check_exists "${dset}" "${cfg_bs}" "${enc}" 42; then
            echo ">>> [Exp2] ${dset} | ${enc} | ${cfg_bs} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp2] Running ${dset} | ${enc} | ${cfg} with bs=2000..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "${enc}" \
            --config "${cfg}" \
            --run_suffix "_bs2000" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 2000 \
            --iterations_stage1a 1500 \
            --iterations_stage1b 800 \
            --iterations_stage2 2200
    done
}

# =====================================================================
# EXPERIMENT 3: The Hybrid Paradigm (alt-gate_hybrid)
# =====================================================================
run_exp3() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 3: Hybrid Paradigm (alt-gate_hybrid: OOF 1A/1B + Full Stage 2)"
    echo "======================================================================"
    local encoders=("pubmedbert" "bert" "flant5")

    # kegg50k
    for enc in "${encoders[@]}"; do
        if check_exists "kegg50k" "alt-gate_hybrid" "${enc}" 42; then
            echo ">>> [Exp3] kegg50k | ${enc} | alt-gate_hybrid | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp3] Running kegg50k | ${enc} | alt-gate_hybrid | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "kegg50k" \
            --encoder "${enc}" \
            --config "alt-gate_hybrid" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 250 \
            --iterations_stage1a 800 \
            --iterations_stage1b 1200 \
            --iterations_stage2 3500
    done

    # suppkg_v1
    for enc in "${encoders[@]}"; do
        if check_exists "suppkg_v1" "alt-gate_hybrid" "${enc}" 42; then
            echo ">>> [Exp3] suppkg_v1 | ${enc} | alt-gate_hybrid | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp3] Running suppkg_v1 | ${enc} | alt-gate_hybrid | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "suppkg_v1" \
            --encoder "${enc}" \
            --config "alt-gate_hybrid" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 2000 \
            --iterations_stage1a 1500 \
            --iterations_stage1b 800 \
            --iterations_stage2 2200
    done
}

# =====================================================================
# EXPERIMENT 4: Ablation Fine-tuning (Stage 1B Iter Sweep & Gate Variants)
# =====================================================================
run_exp4() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 4: Stage 1B Fine-tuning & Stage 1 Gate Variants"
    echo "======================================================================"
    local dset="kegg50k"
    local enc="pubmedbert"

    # Stage 1 gate ablations
    for cfg in "stage1a-only_gate" "stage1b-only_gate_oof"; do
        if check_exists "${dset}" "${cfg}" "${enc}" 42; then
            echo ">>> [Exp4] ${dset} | ${enc} | ${cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp4] Running ${dset} | ${enc} | ${cfg} | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "${enc}" \
            --config "${cfg}" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 250 \
            --iterations_stage1a 800 \
            --iterations_stage1b 1200 \
            --iterations_stage2 3500
    done

    # Stage 1B iter sweeps (300 and 600 iters) on alt-gate_oof
    for it1b in 300 600; do
        local cfg_iter="alt-gate_oof_iter1b${it1b}"
        if check_exists "${dset}" "${cfg_iter}" "${enc}" 42; then
            echo ">>> [Exp4] ${dset} | ${enc} | ${cfg_iter} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp4] Running ${dset} | ${enc} | alt-gate_oof with iters_1b=${it1b}..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "${enc}" \
            --config "alt-gate_oof" \
            --run_suffix "_iter1b${it1b}" \
            --iterations_stage1b "${it1b}" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 250 \
            --iterations_stage1a 800 \
            --iterations_stage2 3500
    done
}

# =====================================================================
# EXPERIMENT 5: Multi-seed Statistical Significance (Seeds 43, 44)
# =====================================================================
run_exp5() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 5: Multi-seed Significance (seeds 43, 44)"
    echo "======================================================================"
    local top_cfgs=("B1" "full-3stage_oof" "alt-gate" "alt-gate_oof" "alt-gate_hybrid")
    local seeds=(43 44)
    local enc="pubmedbert"

    # kegg50k
    for s in "${seeds[@]}"; do
        for cfg in "${top_cfgs[@]}"; do
            if check_exists "kegg50k" "${cfg}" "${enc}" "${s}"; then
                echo ">>> [Exp5] kegg50k | ${enc} | ${cfg} | seed ${s} -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Exp5] Running kegg50k | ${enc} | ${cfg} | seed ${s}..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "kegg50k" \
                --encoder "${enc}" \
                --config "${cfg}" \
                --seed "${s}" \
                --gpu "${GPU}" \
                --graph_batch_size 250 \
                --iterations_stage1a 800 \
                --iterations_stage1b 1200 \
                --iterations_stage2 3500
        done
    done

    # suppkg_v1
    for s in "${seeds[@]}"; do
        for cfg in "${top_cfgs[@]}"; do
            if check_exists "suppkg_v1" "${cfg}" "${enc}" "${s}"; then
                echo ">>> [Exp5] suppkg_v1 | ${enc} | ${cfg} | seed ${s} -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Exp5] Running suppkg_v1 | ${enc} | ${cfg} | seed ${s}..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "suppkg_v1" \
                --encoder "${enc}" \
                --config "${cfg}" \
                --seed "${s}" \
                --gpu "${GPU}" \
                --graph_batch_size 2000 \
                --iterations_stage1a 1500 \
                --iterations_stage1b 800 \
                --iterations_stage2 2200
        done
    done
}

# =====================================================================
# EXPERIMENT 6: Third Dataset Generalization (hetionet_aligned)
# =====================================================================
run_exp6() {
    echo "======================================================================"
    echo ">>> EXPERIMENT 6: Generalization on hetionet_aligned & Gate Analysis"
    echo "======================================================================"
    local dset="hetionet_aligned"
    local enc="pubmedbert"
    local cfgs=("B0" "B1" "full-3stage" "alt-gate" "alt-gate_oof" "alt-gate_hybrid")

    for cfg in "${cfgs[@]}"; do
        if check_exists "${dset}" "${cfg}" "${enc}" 42; then
            echo ">>> [Exp6] ${dset} | ${enc} | ${cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Exp6] Running ${dset} | ${enc} | ${cfg} | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "${enc}" \
            --config "${cfg}" \
            --seed 42 \
            --gpu "${GPU}" \
            --graph_batch_size 2000 \
            --iterations_stage1a 1000 \
            --iterations_stage1b 800 \
            --iterations_stage2 2500
    done
}

case "${EXP_TARGET}" in
    exp1)
        run_exp1
        ;;
    exp2)
        run_exp2
        ;;
    exp3)
        run_exp3
        ;;
    exp4)
        run_exp4
        ;;
    exp5)
        run_exp5
        ;;
    exp6)
        run_exp6
        ;;
    all)
        run_exp1
        run_exp2
        run_exp3
        run_exp4
        run_exp5
        run_exp6
        ;;
    *)
        echo "Unknown target: ${EXP_TARGET}"
        echo "Available: exp1, exp2, exp3, exp4, exp5, exp6, all"
        exit 1
        ;;
esac

echo "======================================================================"
echo "FINISHED TARGET: ${EXP_TARGET}"
echo "======================================================================"
