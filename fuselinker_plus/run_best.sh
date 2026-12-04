#!/usr/bin/env bash
# run_best.sh: Train and evaluate the proposed best FuseLinker+ Hybrid model (Section 13.5)
# Usage:
#   bash fuselinker_plus/run_best.sh [DATASET] [ENCODER] [SEED] [GPU]
# Examples:
#   bash fuselinker_plus/run_best.sh kegg50k pubmedbert 42 0
#   bash fuselinker_plus/run_best.sh suppkg_v1 pubmedbert 42 0
#   bash fuselinker_plus/run_best.sh hetionet_aligned bert 42 0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${ROOT}/FuseLinker2026/.venv/bin/python"

DATA="${1:-kegg50k}"
ENCODER="${2:-pubmedbert}"
SEED="${3:-42}"
GPU="${4:-0}"
shift 4 || true

export DGLBACKEND="pytorch"
export PYTHONPATH="${ROOT}"

echo "======================================================================"
echo ">>> RUNNING BEST MODEL: FuseLinker+ Hybrid (Section 13.5)"
echo ">>> Dataset : ${DATA}"
echo ">>> Encoder : ${ENCODER}"
echo ">>> Seed    : ${SEED}"
echo ">>> GPU     : ${GPU}"
echo "======================================================================"

"${PYTHON}" -m fuselinker_plus.best \
    --data "${DATA}" \
    --encoder "${ENCODER}" \
    --seed "${SEED}" \
    --gpu "${GPU}" \
    "$@"
