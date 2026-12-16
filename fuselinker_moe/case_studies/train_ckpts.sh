#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
CKPT_DIR="${ROOT}/fuselinker_moe/out/ckpts"
LOG_DIR="${ROOT}/fuselinker_moe/out/logs"
mkdir -p "${CKPT_DIR}" "${LOG_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_ckpt() {
  local name="$1"
  local ckpt="$2"
  shift 2
  if [[ -f "${ckpt}" ]]; then
    echo "[SKIP] ${name} -> ${ckpt}"
    return 0
  fi
  echo "[RUN ] ${name}"
  if "${PY}" -m fuselinker_moe.train "$@" --save_ckpt "${ckpt}" > "${LOG_DIR}/${name}.log" 2>&1; then
    echo "[DONE] ${name}"
    tail -n 4 "${LOG_DIR}/${name}.log"
  else
    echo "[FAIL] ${name} (see ${LOG_DIR}/${name}.log)"
    tail -n 15 "${LOG_DIR}/${name}.log"
    return 1
  fi
}

for s in 42 43 44; do
  run_ckpt "cs_kegg50k_s${s}" "${CKPT_DIR}/kegg50k_pubmedbert_s${s}.pt" \
    --data kegg50k --encoder pubmedbert --seed "${s}" \
    --chunk_size 512 --eval_batch_size 128 --path_batch_size 128 \
    --vram_frac 0.085 --tag _cs
done

for s in 42 43 44; do
  FL_MOE_CKPT=1 run_ckpt "cs_hetionet_s${s}" "${CKPT_DIR}/hetionet_pubmedbert_s${s}.pt" \
    --data hetionet_aligned --encoder pubmedbert --seed "${s}" \
    --chunk_size 256 --cold_batch_cap 64 --eval_batch_size 128 --path_batch_size 64 \
    --vram_frac 0.08 --tag _cs
done
