#!/usr/bin/env bash
# run_phase3.sh: Execute Phase 3 Ablations (18 symmetrical configurations on Flan-T5)
# across both kegg50k and suppkg_v1 (seed 42), plus ensure 100% complete symmetric coverage.
set -euo pipefail

export DGLBACKEND="pytorch"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/FuseLinker2026/.venv/bin/python"

CONFIGS=(
    "B0"
    "B1"
    "+gate"
    "+ppr"
    "stage1a-only"
    "stage1b-only"
    "full-3stage"
    "alt-joint"
    "alt-serial"
    "alt-gate"
    "full-3stage_oof"
    "alt-gate_oof"
    "only-text"
    "only-graphtext"
    "no-gnn"
    "only-ppr"
    "no-residual"
    "stage1a-only_oof"
)

echo "======================================================================"
echo "STARTING PHASE 3 ABLATION (Flan-T5 across kegg50k and suppkg_v1)"
echo "Total configs: ${#CONFIGS[@]}"
echo "Configs: ${CONFIGS[*]}"
echo "======================================================================"

check_exists() {
    local dset="$1"
    local cfg="$2"
    local enc="$3"
    local seed="$4"
    "${PYTHON}" -c "
import pandas as pd, sys
try:
    df = pd.read_csv('fuselinker_plus/results/results.csv')
    exists = ((df['dataset'] == sys.argv[1]) & 
              (df['config'] == sys.argv[2]) & 
              (df['encoder'] == sys.argv[3]) & 
              (df['seed'] == int(sys.argv[4]))).any()
    sys.exit(0 if exists else 1)
except Exception:
    sys.exit(1)
" "${dset}" "${cfg}" "${enc}" "${seed}"
}

# 1. kegg50k - Flan-T5 (bs=250, iter_1a=800, iter_1b=1200, iter_2=3500)
echo ">>> [1/3] Running Flan-T5 on kegg50k (seed 42)..."
for cfg in "${CONFIGS[@]}"; do
    if check_exists "kegg50k" "${cfg}" "flant5" 42; then
        echo ">>> kegg50k | flant5 | config: ${cfg} | seed: 42 -> ALREADY EXISTS, SKIPPING."
        continue
    fi
    echo "------------------------------------------------------------------"
    echo ">>> kegg50k | flant5 | config: ${cfg} | seed: 42"
    echo "------------------------------------------------------------------"
    "${PYTHON}" -m fuselinker_plus.train \
        --data kegg50k \
        --encoder flant5 \
        --config "${cfg}" \
        --seed 42 \
        --graph_batch_size 250 \
        --iterations_stage1a 800 \
        --iterations_stage1b 1200 \
        --iterations_stage2 3500
done

# 2. suppkg_v1 - Flan-T5 (bs=2000, iter_1a=1500, iter_1b=800, iter_2=2200)
echo ">>> [2/3] Running Flan-T5 on suppkg_v1 (seed 42)..."
for cfg in "${CONFIGS[@]}"; do
    if check_exists "suppkg_v1" "${cfg}" "flant5" 42; then
        echo ">>> suppkg_v1 | flant5 | config: ${cfg} | seed: 42 -> ALREADY EXISTS, SKIPPING."
        continue
    fi
    echo "------------------------------------------------------------------"
    echo ">>> suppkg_v1 | flant5 | config: ${cfg} | seed: 42"
    echo "------------------------------------------------------------------"
    "${PYTHON}" -m fuselinker_plus.train \
        --data suppkg_v1 \
        --encoder flant5 \
        --config "${cfg}" \
        --seed 42 \
        --graph_batch_size 2000 \
        --iterations_stage1a 1500 \
        --iterations_stage1b 800 \
        --iterations_stage2 2200
done

# 3. suppkg_v1 - Complement missing PubMedBERT configs (bs=2000) for 100% symmetric matrix
echo ">>> [3/3] Checking and completing any missing configs for PubMedBERT on suppkg_v1..."
for cfg in "${CONFIGS[@]}"; do
    if check_exists "suppkg_v1" "${cfg}" "pubmedbert" 42; then
        continue
    fi
    echo "------------------------------------------------------------------"
    echo ">>> suppkg_v1 | pubmedbert | config: ${cfg} | seed: 42"
    echo "------------------------------------------------------------------"
    "${PYTHON}" -m fuselinker_plus.train \
        --data suppkg_v1 \
        --encoder pubmedbert \
        --config "${cfg}" \
        --seed 42 \
        --graph_batch_size 2000 \
        --iterations_stage1a 1500 \
        --iterations_stage1b 800 \
        --iterations_stage2 2200
done

echo "======================================================================"
echo "PHASE 3 (Flan-T5 + Full Symmetric Matrix) COMPLETED SUCCESSFULLY!"
echo "======================================================================"
