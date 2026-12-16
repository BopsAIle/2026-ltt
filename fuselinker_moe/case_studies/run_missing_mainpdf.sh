#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG_DIR="${ROOT}/fuselinker_moe/out/logs"
CKPT_DIR="${ROOT}/fuselinker_moe/out/ckpts"
mkdir -p "${LOG_DIR}" "${CKPT_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FL_MOE_CKPT=1

run_job() {
  local name="$1"
  shift
  local done_file="${LOG_DIR}/${name}.done"
  local log_file="${LOG_DIR}/${name}.log"
  if [[ -f "${done_file}" ]]; then
    echo "[SKIP] ${name}"
    return 0
  fi
  echo "[RUN ] ${name}"
  if "${PY}" -m fuselinker_moe.train "$@" > "${log_file}" 2>&1; then
    touch "${done_file}"
    echo "[DONE] ${name}"
    tail -n 6 "${log_file}"
  else
    echo "[FAIL] ${name} (see ${log_file})"
    tail -n 20 "${log_file}"
    return 1
  fi
}

# 1) Multi-seed (43, 44) BERT Base & Flan-T5 Base on KEGG50k (N=16201, <1.2 GB VRAM)
for enc in bert flant5; do
  for s in 43 44; do
    run_job "kegg50k_${enc}_s${s}_v2" \
      --data kegg50k --encoder "${enc}" --seed "${s}" \
      --chunk_size 512 --eval_batch_size 256 --path_batch_size 64 \
      --vram_frac 0.08 --tag _v2
  done
done

# 2) Multi-seed (43, 44) BERT Base & Flan-T5 Base on Hetionet (N=19930, <1.8 GB VRAM)
for enc in bert flant5; do
  for s in 43 44; do
    run_job "hetionet_${enc}_s${s}_v2" \
      --data hetionet_aligned --encoder "${enc}" --seed "${s}" \
      --chunk_size 256 --cold_batch_cap 64 --eval_batch_size 128 --path_batch_size 64 \
      --vram_frac 0.08 --tag _v2
  done
done

# 3) SuppKG (N=38915): chunk_size 64 keeps VRAM peak <1.75 GB (identical math gradients)
run_job "suppkg_pubmedbert_s42_sampled" \
  --data suppkg_v1 --encoder pubmedbert --seed 42 \
  --chunk_size 64 --cold_batch_cap 32 --eval_batch_size 64 --path_batch_size 32 \
  --vram_frac 0.085 --eval_sampled 1 --tag _sampled \
  --save_ckpt "${CKPT_DIR}/suppkg_pubmedbert_s42.pt"

for enc in bert flant5; do
  for s in 43 44; do
    run_job "suppkg_${enc}_s${s}_v2" \
      --data suppkg_v1 --encoder "${enc}" --seed "${s}" \
      --chunk_size 64 --cold_batch_cap 32 --eval_batch_size 64 --path_batch_size 32 \
      --vram_frac 0.085 --tag _v2
  done
done

# 4) PrimeKG sampled-100 (run if free VRAM >= 4000 MiB when we reach this step)
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [[ "${FREE_MIB}" -ge 4000 ]]; then
  for enc in pubmedbert bert flant5; do
    run_job "primekg_${enc}_s42_sampled" \
      --data primekg --encoder "${enc}" --seed 42 \
      --max_steps 1200 --batch_size 2048 --chunk_size 128 --cold_batch_cap 32 \
      --eval_batch_size 64 --path_batch_size 32 --lr_sparse 3e-3 --lr_neural 2e-3 \
      --gnn_refresh 64 --vram_frac 0.25 --eval_sampled 1 --tag _sampled \
      --save_ckpt "${CKPT_DIR}/primekg_${enc}_s42.pt"
  done
else
  echo "[INFO] PrimeKG skipped on GPU: free=${FREE_MIB} MiB (<4000 MiB)"
fi
