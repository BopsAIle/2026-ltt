#!/usr/bin/env bash
# Sequential queue for the supplementary tables rebuilt with FL++ v2 (2026-12-09).
# GPU is saturated by one run, so runs are sequential. Each run appends to fuselinker_v2/results/*.jsonl.
cd /home/anhlq/Documents/2026-ltt || exit 1
export HF_HUB_DISABLE_XET=1
PY=FuseLinker2026/.venv/bin/python
LOG=fuselinker_v2/out/supp_logs
mkdir -p "$LOG"

run() {  # run <logname> <args...>
  local name=$1; shift
  if [ -f "$LOG/$name.done" ]; then echo "skip $name"; return; fi
  echo "$(date '+%F %T') START $name" >> "$LOG/queue.log"
  if $PY -m fuselinker_v2.train "$@" > "$LOG/$name.log" 2>&1; then
    touch "$LOG/$name.done"; echo "$(date '+%F %T') OK    $name" >> "$LOG/queue.log"
  else
    echo "$(date '+%F %T') FAIL  $name" >> "$LOG/queue.log"
  fi
}

# (6) PrimeKG, 100-negative sampled protocol (same budget/command as _b1200_v2)
for enc in pubmedbert bert flant5; do
  run prime_${enc} --data primekg --encoder $enc --seed 42 --max_steps 1200 --lr_sparse 3e-3 --cold_batch_cap 64 \
      --eval_batch_size 128 --vram_frac 0.55 --eval_sampled 1 --tag _b1200_v2s
done

# (4) KLaR per-query ranks for degree-by-query-node table
if [ ! -f "$LOG/klar_ranks.done" ]; then
  $PY fuselinker_v2/supp_scripts/klar_ranks.py kegg50k,hetionet_aligned,suppkg_v1 pubmedbert > "$LOG/klar_ranks.log" 2>&1 \
    && touch "$LOG/klar_ranks.done"
  echo "$(date '+%F %T') klar_ranks exit $?" >> "$LOG/queue.log"
fi

# (3) Cumulative ablation, PubMedBERT seed 42: start with everything off, add components in pipeline order
declare -a STEP
STEP[0]="--input_norm minmax --use_oof_stage1 0 --stage1a_steps 0 --stage1b_epochs 0 --use_e_id 0 --use_rotate 0 --lambda_cold_q 0 --lambda_cold_a 0 --use_struct_pairwise 0"
STEP[1]="--use_oof_stage1 0 --stage1a_steps 0 --stage1b_epochs 0 --use_e_id 0 --use_rotate 0 --lambda_cold_q 0 --lambda_cold_a 0 --use_struct_pairwise 0"
STEP[2]="--use_e_id 0 --use_rotate 0 --lambda_cold_q 0 --lambda_cold_a 0 --use_struct_pairwise 0"
STEP[3]="--use_rotate 0 --lambda_cold_q 0 --lambda_cold_a 0 --use_struct_pairwise 0"
STEP[4]="--lambda_cold_q 0 --lambda_cold_a 0 --use_struct_pairwise 0"
STEP[5]="--use_struct_pairwise 0"
STEP[6]=""
for ds in suppkg_v1 hetionet_aligned kegg50k; do
  for i in 0 1 2 3 4 5 6; do
    run incr${i}_${ds} --data $ds --encoder pubmedbert --seed 42 --vram_frac 0.45 ${STEP[$i]} --tag _incr${i}
  done
done

# (5) Module ablation with BERT Base and Flan-T5 Base (flags as in the PubMedBERT _abl_* runs), seed 42 first
declare -A ABL
ABL[_abl_minmax]="--input_norm minmax"
ABL[_abl_unfreeze]="--freeze_llm 0"
ABL[_abl_no_oof]="--use_oof_stage1 0"
ABL[_abl_no_pairwise]="--use_struct_pairwise 0"
ABL[_abl_no_eid]="--use_e_id 0"
ABL[_abl_no_rotate]="--use_rotate 0"
ABL[_abl_no_cold]="--lambda_cold_q 0 --lambda_cold_a 0"
ABL[_abl_no_1a]="--stage1a_steps 0"
ABL[_abl_no_1b]="--stage1b_epochs 0"
for sd in 42 43 44; do
  for enc in bert flant5; do
    for ds in kegg50k hetionet_aligned; do
      for tag in _abl_no_pairwise _abl_no_eid _abl_no_rotate _abl_no_oof _abl_no_cold _abl_no_1a _abl_unfreeze _abl_minmax _abl_no_1b; do
        run abl_${enc}_${ds}_s${sd}${tag} --data $ds --encoder $enc --seed $sd --vram_frac 0.45 ${ABL[$tag]} --tag $tag
      done
    done
  done
done
echo "$(date '+%F %T') QUEUE DONE" >> "$LOG/queue.log"
