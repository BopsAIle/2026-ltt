#!/usr/bin/env bash
# Retrain PrismLink-Lite with checkpoint + rank dumps for the case studies.
# Same flags as prismlink_lite/run_lite.sh, plus --save_checkpoint 1 --save_ranks 1, tag _cs.
set -uo pipefail
ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG="${ROOT}/case-study/lite_cs/out/train"
mkdir -p "${LOG}"
export PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 1 --save_checkpoint 1"

run() { local n="$1"; shift
  [[ -f "${LOG}/${n}.done" ]] && { echo "[SKIP] $n"; return 0; }
  echo "[RUN ] $n $(date +%T)"
  if "${PY}" -m prismlink_lite.train "$@" ${LITE} > "${LOG}/${n}.log" 2>&1; then
    touch "${LOG}/${n}.done"; echo "[DONE] $n $(date +%T)"
  else echo "[FAIL] $n"; tail -5 "${LOG}/${n}.log"; fi
}

run primekg_pubmedbert_s42_cs   --data primekg --encoder pubmedbert --seed 42 --max_steps 1200 \
    --lr_sparse 3e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _cs
for s in 42 43 44; do
  run "kegg50k_pubmedbert_s${s}_cs" --data kegg50k --encoder pubmedbert --seed "$s" --tag _cs
done
for s in 42 43 44; do
  run "hetionet_aligned_pubmedbert_s${s}_cs" --data hetionet_aligned --encoder pubmedbert --seed "$s" --tag _cs
done
echo "ALL FINISHED $(date +%T)"
