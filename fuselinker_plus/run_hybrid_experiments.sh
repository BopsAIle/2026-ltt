#!/usr/bin/env bash
# run_hybrid_experiments.sh: Execute comprehensive experiments on the Hybrid paradigm
# Groups:
#   group1: Stage 1B iters sweep (300 & 600 iters) on alt-gate_hybrid (kegg50k & suppkg_v1)
#   group2: Hybrid ablation configs (full-3stage_hybrid, stage1a-only_hybrid, no-residual_hybrid)
#   group3: Multi-seed (seeds 43, 44) for BERT & Flan-T5 on alt-gate_hybrid (kegg50k & suppkg_v1)
#   group4: Hetionet generalization (BERT, Flan-T5 & multi-seed on hetionet_aligned)
#   all: run all groups sequentially
set -euo pipefail

export DGLBACKEND="pytorch"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/FuseLinker2026/.venv/bin/python"
RESULTS_CSV="${ROOT_DIR}/fuselinker_plus/results/results.csv"

GROUP="${1:-all}"
GPU="${2:-0}"

echo "======================================================================"
echo "RUNNING HYBRID MODEL EXPERIMENTS: Target=${GROUP} | GPU=${GPU}"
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
# GROUP 1: Stage 1B Iteration Sweep on alt-gate_hybrid (300 and 600 iters)
# =====================================================================
run_group1() {
    echo "======================================================================"
    echo ">>> GROUP 1: Stage 1B Tuning on alt-gate_hybrid (300 & 600 iters)"
    echo "======================================================================"
    local enc="pubmedbert"

    # 1. kegg50k (bs=250, 1a=800, s2=3500)
    for it1b in 300 600; do
        local cfg_sfx="_iter1b${it1b}"
        local full_cfg="alt-gate_hybrid${cfg_sfx}"
        if check_exists "kegg50k" "${full_cfg}" "${enc}" 42; then
            echo ">>> [Group 1] kegg50k | ${enc} | ${full_cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 1] Running kegg50k | ${enc} | ${full_cfg} (1b=${it1b})..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "kegg50k" \
            --encoder "${enc}" \
            --config "alt-gate_hybrid" \
            --run_suffix "${cfg_sfx}" \
            --iterations_stage1a 800 \
            --iterations_stage1b "${it1b}" \
            --iterations_stage2 3500 \
            --graph_batch_size 250 \
            --seed 42 \
            --gpu "${GPU}"
    done

    # 2. suppkg_v1 (bs=2000, 1a=1500, s2=2200)
    for it1b in 300 600; do
        local cfg_sfx="_iter1b${it1b}"
        local full_cfg="alt-gate_hybrid${cfg_sfx}"
        if check_exists "suppkg_v1" "${full_cfg}" "${enc}" 42; then
            echo ">>> [Group 1] suppkg_v1 | ${enc} | ${full_cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 1] Running suppkg_v1 | ${enc} | ${full_cfg} (1b=${it1b})..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "suppkg_v1" \
            --encoder "${enc}" \
            --config "alt-gate_hybrid" \
            --run_suffix "${cfg_sfx}" \
            --iterations_stage1a 1500 \
            --iterations_stage1b "${it1b}" \
            --iterations_stage2 2200 \
            --graph_batch_size 2000 \
            --seed 42 \
            --gpu "${GPU}"
    done
}

# =====================================================================
# GROUP 2: Hybrid Architectural Ablation
# =====================================================================
run_group2() {
    echo "======================================================================"
    echo ">>> GROUP 2: Hybrid Ablations (full-3stage_hybrid, stage1a-only_hybrid, no-residual_hybrid)"
    echo "======================================================================"
    local enc="pubmedbert"
    local cfgs=("full-3stage_hybrid" "stage1a-only_hybrid" "no-residual_hybrid")

    # 1. kegg50k
    for cfg in "${cfgs[@]}"; do
        if check_exists "kegg50k" "${cfg}" "${enc}" 42; then
            echo ">>> [Group 2] kegg50k | ${enc} | ${cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 2] Running kegg50k | ${enc} | ${cfg} | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "kegg50k" \
            --encoder "${enc}" \
            --config "${cfg}" \
            --iterations_stage1a 800 \
            --iterations_stage1b 1200 \
            --iterations_stage2 3500 \
            --graph_batch_size 250 \
            --seed 42 \
            --gpu "${GPU}"
    done

    # 2. suppkg_v1
    for cfg in "${cfgs[@]}"; do
        if check_exists "suppkg_v1" "${cfg}" "${enc}" 42; then
            echo ">>> [Group 2] suppkg_v1 | ${enc} | ${cfg} | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 2] Running suppkg_v1 | ${enc} | ${cfg} | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "suppkg_v1" \
            --encoder "${enc}" \
            --config "${cfg}" \
            --iterations_stage1a 1500 \
            --iterations_stage1b 800 \
            --iterations_stage2 2200 \
            --graph_batch_size 2000 \
            --seed 42 \
            --gpu "${GPU}"
    done
}

# =====================================================================
# GROUP 3: Multi-seed (seeds 43, 44) for BERT & Flan-T5 on alt-gate_hybrid
# =====================================================================
run_group3() {
    echo "======================================================================"
    echo ">>> GROUP 3: Multi-seed (43, 44) for BERT & Flan-T5 on alt-gate_hybrid"
    echo "======================================================================"
    local encoders=("bert" "flant5")
    local seeds=(43 44)

    # 1. kegg50k
    for enc in "${encoders[@]}"; do
        for s in "${seeds[@]}"; do
            if check_exists "kegg50k" "alt-gate_hybrid" "${enc}" "${s}"; then
                echo ">>> [Group 3] kegg50k | ${enc} | alt-gate_hybrid | seed ${s} -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Group 3] Running kegg50k | ${enc} | alt-gate_hybrid | seed ${s}..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "kegg50k" \
                --encoder "${enc}" \
                --config "alt-gate_hybrid" \
                --iterations_stage1a 800 \
                --iterations_stage1b 1200 \
                --iterations_stage2 3500 \
                --graph_batch_size 250 \
                --seed "${s}" \
                --gpu "${GPU}"
        done
    done

    # 2. suppkg_v1
    for enc in "${encoders[@]}"; do
        for s in "${seeds[@]}"; do
            if check_exists "suppkg_v1" "alt-gate_hybrid" "${enc}" "${s}"; then
                echo ">>> [Group 3] suppkg_v1 | ${enc} | alt-gate_hybrid | seed ${s} -> EXISTS, skipping."
                continue
            fi
            echo ">>> [Group 3] Running suppkg_v1 | ${enc} | alt-gate_hybrid | seed ${s}..."
            "${PYTHON}" -m fuselinker_plus.train \
                --data "suppkg_v1" \
                --encoder "${enc}" \
                --config "alt-gate_hybrid" \
                --iterations_stage1a 1500 \
                --iterations_stage1b 800 \
                --iterations_stage2 2200 \
                --graph_batch_size 2000 \
                --seed "${s}" \
                --gpu "${GPU}"
        done
    done
}

# =====================================================================
# GROUP 4: Hetionet Generalization (BERT, Flan-T5 & multi-seed on hetionet_aligned)
# =====================================================================
run_group4() {
    echo "======================================================================"
    echo ">>> GROUP 4: Hetionet Generalization (alt-gate_hybrid)"
    echo "======================================================================"
    local dset="hetionet_aligned"

    # BERT & Flan-T5 seed 42
    for enc in "bert" "flant5"; do
        if check_exists "${dset}" "alt-gate_hybrid" "${enc}" 42; then
            echo ">>> [Group 4] ${dset} | ${enc} | alt-gate_hybrid | seed 42 -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 4] Running ${dset} | ${enc} | alt-gate_hybrid | seed 42..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "${enc}" \
            --config "alt-gate_hybrid" \
            --iterations_stage1a 1000 \
            --iterations_stage1b 800 \
            --iterations_stage2 2500 \
            --graph_batch_size 2000 \
            --seed 42 \
            --gpu "${GPU}"
    done

    # PubMedBERT seeds 43, 44 for hetionet_aligned statistical significance
    for s in 43 44; do
        if check_exists "${dset}" "alt-gate_hybrid" "pubmedbert" "${s}"; then
            echo ">>> [Group 4] ${dset} | pubmedbert | alt-gate_hybrid | seed ${s} -> EXISTS, skipping."
            continue
        fi
        echo ">>> [Group 4] Running ${dset} | pubmedbert | alt-gate_hybrid | seed ${s}..."
        "${PYTHON}" -m fuselinker_plus.train \
            --data "${dset}" \
            --encoder "pubmedbert" \
            --config "alt-gate_hybrid" \
            --iterations_stage1a 1000 \
            --iterations_stage1b 800 \
            --iterations_stage2 2500 \
            --graph_batch_size 2000 \
            --seed "${s}" \
            --gpu "${GPU}"
    done
}

case "${GROUP}" in
    group1)
        run_group1
        ;;
    group2)
        run_group2
        ;;
    group3)
        run_group3
        ;;
    group4)
        run_group4
        ;;
    all)
        run_group1
        run_group2
        run_group3
        run_group4
        ;;
    *)
        echo "Unknown group: ${GROUP}"
        echo "Available: group1, group2, group3, group4, all"
        exit 1
        ;;
esac

echo "======================================================================"
echo "FINISHED ALL REQUESTED EXPERIMENTS FOR: ${GROUP}"
echo "======================================================================"
