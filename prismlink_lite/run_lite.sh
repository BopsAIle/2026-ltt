#!/usr/bin/env bash
# PrismLink-Lite: full benchmark (Table 1 protocol of the PrismLink paper).
# KEGG50k / Hetionet / SuppKG: 3 seeds x 3 encoders; PrimeKG: seed 42 x 3 encoders, 1200-step budget.
# Finished runs are skipped (marker file <name>.done in out/logs).
set -uo pipefail

ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG_DIR="${ROOT}/prismlink_lite/out/logs"
mkdir -p "${LOG_DIR}"
export PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Modules removed from PrismLink (see prismlink_lite/model.py flags)
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 0"

run_one() {
  local name="$1"; shift
  if [[ -f "${LOG_DIR}/${name}.done" ]]; then echo "[SKIP] ${name}"; return 0; fi
  echo "[RUN ] ${name}"
  # shellcheck disable=SC2086
  if "${PY}" -m prismlink_lite.train "$@" ${LITE} > "${LOG_DIR}/${name}.log" 2>&1; then
    touch "${LOG_DIR}/${name}.done"; echo "[DONE] ${name}"
  else
    echo "[FAIL] ${name}"
  fi
}

lane_a() {  # KEGG50k then SuppKG
  for ds in kegg50k suppkg_v1; do
    for enc in pubmedbert bert flant5; do
      for s in 42 43 44; do
        run_one "${ds}_${enc}_s${s}_lite" --data "${ds}" --encoder "${enc}" --seed "${s}" --tag _lite
      done
    done
  done
}

lane_b() {  # Hetionet
  for enc in pubmedbert bert flant5; do
    for s in 42 43 44; do
      run_one "hetionet_aligned_${enc}_s${s}_lite" --data hetionet_aligned --encoder "${enc}" --seed "${s}" --tag _lite
    done
  done
}

lane_a & sleep 60; lane_b & wait

for enc in pubmedbert bert flant5; do
  run_one "primekg_${enc}_s42_lite_b1200" --data primekg --encoder "${enc}" --seed 42 --max_steps 1200 \
    --lr_sparse 3e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _lite_b1200
done
echo "ALL FINISHED"
