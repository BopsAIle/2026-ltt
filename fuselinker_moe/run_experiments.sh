#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG_DIR="${ROOT}/fuselinker_moe/out/logs"
mkdir -p "${LOG_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one() {
  local name="$1"
  shift
  local done_file="${LOG_DIR}/${name}.done"
  local log_file="${LOG_DIR}/${name}.log"
  if [[ -f "${done_file}" ]]; then
    echo "[SKIP] ${name}"
    return 0
  fi
  echo "[RUN ] ${name} -> $*"
  if "${PY}" -m fuselinker_moe.train "$@" > "${log_file}" 2>&1; then
    touch "${done_file}"
    echo "[DONE] ${name}"
    tail -n 5 "${log_file}"
  else
    echo "[FAIL] ${name} (see ${log_file})"
    return 1
  fi
}

PHASE="${1:-all}"

if [[ "${PHASE}" == "bench" || "${PHASE}" == "all" ]]; then
  # Full 3-seed (42, 43, 44) across all 3 encoders on kegg50k, hetionet_aligned, suppkg_v1
  for enc in pubmedbert bert flant5; do
    for s in 42 43 44; do
      run_one "kegg50k_${enc}_s${s}_v4" --data kegg50k --encoder "${enc}" --seed "${s}" --chunk_size 1024 --eval_batch_size 256 --tag _v4
      run_one "hetionet_${enc}_s${s}_v4" --data hetionet_aligned --encoder "${enc}" --seed "${s}" --chunk_size 512 --cold_batch_cap 64 --eval_batch_size 256 --tag _v4
      run_one "suppkg_${enc}_s${s}_v4" --data suppkg_v1 --encoder "${enc}" --seed "${s}" --chunk_size 256 --cold_batch_cap 32 --eval_batch_size 128 --tag _v4
    done
  done

  # PrimeKG at matched 600-step KLaR budget & 1200-step KGE/PrismLink budget (3 seeds on PubMedBERT)
  for enc in pubmedbert bert flant5; do
    run_one "primekg_${enc}_s42_v4_b600" --data primekg --encoder "${enc}" --seed 42 --max_steps 600 --batch_size 2048 --chunk_size 128 --cold_batch_cap 32 --eval_batch_size 64 --path_batch_size 32 --lr_sparse 3e-3 --lr_neural 2e-3 --gnn_refresh 64 --tag _v4_b600
  done
  for s in 42 43 44; do
    run_one "primekg_pubmedbert_s${s}_v4_b1200" --data primekg --encoder pubmedbert --seed "${s}" --max_steps 1200 --batch_size 2048 --chunk_size 128 --cold_batch_cap 32 --eval_batch_size 64 --path_batch_size 32 --lr_sparse 3e-3 --lr_neural 2e-3 --gnn_refresh 64 --tag _v4_b1200
  done
  for enc in bert flant5; do
    run_one "primekg_${enc}_s42_v4_b1200" --data primekg --encoder "${enc}" --seed 42 --max_steps 1200 --batch_size 2048 --chunk_size 128 --cold_batch_cap 32 --eval_batch_size 64 --path_batch_size 32 --lr_sparse 3e-3 --lr_neural 2e-3 --gnn_refresh 64 --tag _v4_b1200
  done
fi

if [[ "${PHASE}" == "ablation" || "${PHASE}" == "all" ]]; then
  declare -A ABL
  ABL[_v4_abl_no_path]="--use_path_expert 0"
  ABL[_v4_abl_no_path_cal]="--path_steps 0"
  ABL[_v4_abl_no_rotate]="--use_rotate_expert 0"
  ABL[_v4_abl_no_ind]="--use_ind_expert 0"
  ABL[_v4_abl_fixed_router]="--fixed_router 1"
  ABL[_v4_abl_no_oof]="--use_oof 0"
  ABL[_v4_abl_no_cold]="--lambda_cold 0.0"
  ABL[_v4_abl_no_gnn]="--rgcn_layers 0"
  ABL[_v4_abl_no_ptype]="--use_ptype 0"
  ABL[_v4_abl_no_hom_imp]="--homolog_impute 0"

  for tag in _v4_abl_no_path _v4_abl_no_path_cal _v4_abl_no_rotate _v4_abl_no_ind _v4_abl_fixed_router _v4_abl_no_oof _v4_abl_no_gnn _v4_abl_no_ptype; do
    # shellcheck disable=SC2086
    run_one "kegg50k_pubmedbert_s42${tag}" --data kegg50k --encoder pubmedbert --seed 42 --chunk_size 1024 --eval_batch_size 256 ${ABL[$tag]} --tag "${tag}"
  done

  for tag in _v4_abl_no_path _v4_abl_no_path_cal _v4_abl_no_rotate _v4_abl_no_ind _v4_abl_fixed_router _v4_abl_no_oof _v4_abl_no_cold _v4_abl_no_gnn _v4_abl_no_ptype _v4_abl_no_hom_imp; do
    # shellcheck disable=SC2086
    run_one "hetionet_pubmedbert_s42${tag}" --data hetionet_aligned --encoder pubmedbert --seed 42 --chunk_size 512 --cold_batch_cap 64 --eval_batch_size 256 ${ABL[$tag]} --tag "${tag}"
  done
fi
