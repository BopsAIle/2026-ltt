#!/usr/bin/env bash
# Task 3: SuppKG checkpoints + saved ranks for the AUC/AURC and mechanism analyses.
set -uo pipefail
ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG_DIR="${ROOT}/prismlink_lite/out/logs"
mkdir -p "${LOG_DIR}"
export PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10"
for s in 42 43 44; do
  name="suppkg_v1_pubmedbert_s${s}_cs"
  if [[ -f "${LOG_DIR}/${name}.done" ]]; then echo "[SKIP] ${name}"; continue; fi
  echo "[RUN ] ${name} $(date +%T)"
  # shellcheck disable=SC2086
  if "${PY}" -m prismlink_lite.train ${LITE} --data suppkg_v1 --encoder pubmedbert --seed "${s}" \
       --cold_batch_cap 128 --eval_batch_size 256 --save_ranks 1 --save_checkpoint 1 --tag _cs \
       > "${LOG_DIR}/${name}.log" 2>&1; then
    touch "${LOG_DIR}/${name}.done"; echo "[DONE] ${name} $(date +%T)"
  else
    echo "[FAIL] ${name}"; tail -5 "${LOG_DIR}/${name}.log"
  fi
done
echo "SUPPKG CS FINISHED $(date +%T)"
