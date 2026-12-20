#!/usr/bin/env bash
# PrismLink-Lite: component ablation on the FULL test set (FuseLinker-MoE Table 5 protocol).
#
# KEGG50k : 3 seeds (42/43/44) per variant.
# Hetionet: seed 42 only (each run ~410 s; see the plan's seed-coverage ruling).
#
# Four KEGG variants (no1a / nopair / norotate / noeid) were already produced at 3 seeds by
# case-study/lite_cs/scripts/train_abl.sh and are REUSED from results_kegg50k.jsonl -- their
# stored args differ from the full config by exactly one flag each (verified).
#
# Finished runs are skipped via marker files in out/logs/<name>.done
set -uo pipefail

ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG_DIR="${ROOT}/prismlink_lite/out/logs"
mkdir -p "${LOG_DIR}"
export PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 0 --save_checkpoint 0"

run_one() {
  local name="$1"; shift
  if [[ -f "${LOG_DIR}/${name}.done" ]]; then echo "[SKIP] ${name}"; return 0; fi
  echo "[RUN ] ${name} $(date +%T)"
  # NOTE: ${LITE} comes FIRST so a variant's own flags win (argparse is last-wins). Reversing
  # this silently makes every --channels override a no-op.
  # shellcheck disable=SC2086
  if "${PY}" -m prismlink_lite.train ${LITE} "$@" > "${LOG_DIR}/${name}.log" 2>&1; then
    touch "${LOG_DIR}/${name}.done"; echo "[DONE] ${name} $(date +%T)"
  else
    echo "[FAIL] ${name}"; tail -3 "${LOG_DIR}/${name}.log"
  fi
}

# Variant name -> override flags (appended after ${LITE}, so they win).
declare -A ABL
ABL[nocal]="--pair_calib 0"
ABL[nognn]="--rgcn_layers 0"
ABL[nooof]="--use_oof_stage1 0"
ABL[nocold]="--lambda_cold_q 0 --lambda_cold_a 0"
ABL[notext]="--channels 2,5,8"
ABL[fixblend]="--fixed_blend 1.0"
ABL[noptype]="--use_ptype 0"
# Reused on KEGG, still needed on Hetionet:
ABL[no1a]="--stage1a_steps 0"
ABL[nopair]="--use_struct_pairwise 0"
ABL[norotate]="--use_rotate 0"
ABL[noeid]="--use_e_id 0"

# Leave-one-channel-out (appendix), KEGG seed 42 only.
declare -A CH
CH[ch_no2]="--channels 5,8,9,10"
CH[ch_no5]="--channels 2,8,9,10"
CH[ch_no8]="--channels 2,5,9,10"
CH[ch_no9]="--channels 2,5,8,10"
CH[ch_no10]="--channels 2,5,8,9"

KEGG_NEW="nocal nognn nooof nocold notext fixblend noptype"
HET_ALL="nocal nognn nooof nocold notext fixblend noptype no1a nopair norotate noeid"

lane_kegg() {
  for v in ${KEGG_NEW}; do
    for s in 42 43 44; do
      # shellcheck disable=SC2086
      run_one "kegg50k_pubmedbert_s${s}_abl_${v}" --data kegg50k --encoder pubmedbert --seed "${s}" ${ABL[$v]} --tag "_abl_${v}"
    done
  done
  for v in "${!CH[@]}"; do
    # shellcheck disable=SC2086
    run_one "kegg50k_pubmedbert_s42_abl_${v}" --data kegg50k --encoder pubmedbert --seed 42 ${CH[$v]} --tag "_abl_${v}"
  done
}

lane_het() {
  for v in ${HET_ALL}; do
    # shellcheck disable=SC2086
    run_one "hetionet_aligned_pubmedbert_s42_abl_${v}" --data hetionet_aligned --encoder pubmedbert --seed 42 \
      --cold_batch_cap 64 ${ABL[$v]} --tag "_abl_${v}"
  done
}

lane_kegg &
sleep 60
lane_het &
wait
echo "ABLATION FINISHED $(date +%T)"
