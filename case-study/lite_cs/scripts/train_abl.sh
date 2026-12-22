#!/usr/bin/env bash
# D2: ablations of PrismLink-Lite on Kegg50k, 3 seeds each, same budget as the main run.
set -uo pipefail
ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG="${ROOT}/case-study/lite_cs/out/train"
mkdir -p "${LOG}"
export PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 1 --save_checkpoint 0"

run() { local n="$1"; shift
  [[ -f "${LOG}/${n}.done" ]] && { echo "[SKIP] $n"; return 0; }
  echo "[RUN ] $n $(date +%T)"
  if "${PY}" -m prismlink_lite.train "$@" ${LITE} > "${LOG}/${n}.log" 2>&1; then
    touch "${LOG}/${n}.done"; echo "[DONE] $n $(date +%T)"
  else echo "[FAIL] $n"; tail -3 "${LOG}/${n}.log"; fi
}

for s in 42 43 44; do
  run "kegg_abl_no1a_s${s}"      --data kegg50k --encoder pubmedbert --seed "$s" --stage1a_steps 0       --tag _abl_no1a
  run "kegg_abl_nopair_s${s}"    --data kegg50k --encoder pubmedbert --seed "$s" --use_struct_pairwise 0 --tag _abl_nopair
  run "kegg_abl_norotate_s${s}"  --data kegg50k --encoder pubmedbert --seed "$s" --use_rotate 0          --tag _abl_norotate
  run "kegg_abl_noeid_s${s}"     --data kegg50k --encoder pubmedbert --seed "$s" --use_e_id 0            --tag _abl_noeid
done
echo "ABL FINISHED $(date +%T)"
