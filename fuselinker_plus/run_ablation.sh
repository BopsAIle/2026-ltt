#!/usr/bin/env bash
# Task 5: 10 configs x 3 seeds on one dataset (3-Stage vs Joint & Ablation).
#   bash fuselinker_plus/run_ablation.sh kegg50k "42 43 44"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/FuseLinker2026/.venv/bin/python"
DATA="${1:-kegg50k}"; SEEDS="${2:-42 43 44}"; shift 2 || true
CONFIGS=(B0 B1 +gate +ppr stage1a-only stage1b-only full-3stage alt-joint alt-serial alt-gate)
cd "$ROOT"
for seed in $SEEDS; do
  for cfg in "${CONFIGS[@]}"; do
    RUN_DIR="$ROOT/fuselinker_plus/runs/$DATA/${cfg}_pubmedbert_rich/seed${seed}"
    if [ -f "$RUN_DIR/test_results.json" ] && [ "${FORCE_RERUN:-0}" != "1" ]; then
      echo "=== SKIP $DATA $cfg seed $seed (already completed in $RUN_DIR) ==="
      continue
    fi
    echo "=== $DATA $cfg seed $seed ==="
    "$PY" -m fuselinker_plus.train --data "$DATA" --config "$cfg" --seed "$seed" "$@"
  done
  if [ "${RUN_OOF:-1}" = "1" ]; then
    OOF_DIR="$ROOT/fuselinker_plus/runs/$DATA/full-3stage_pubmedbert_rich/seed${seed}_oof"
    if [ -f "$OOF_DIR/test_results.json" ] && [ "${FORCE_RERUN:-0}" != "1" ]; then
      echo "=== SKIP $DATA full-3stage_oof seed $seed (already completed in $OOF_DIR) ==="
    else
      echo "=== $DATA full-3stage (OOF) seed $seed ==="
      "$PY" -m fuselinker_plus.train --data "$DATA" --config full-3stage --graphtext_version oof --seed "$seed" --run_suffix _oof "$@"
    fi
  fi
done
"$PY" -m fuselinker_plus.summarize --dataset "$DATA"
