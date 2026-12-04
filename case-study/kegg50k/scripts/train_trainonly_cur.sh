#!/usr/bin/env bash
# Reference: FL++ best config, CURRENT code, Kegg50k TRAIN split only (same flags as train_all.sh).
set -euo pipefail
ROOT=/home/anhlq/Documents/2026-ltt; CS=$ROOT/case-study/kegg50k; PY=$ROOT/FuseLinker2026/.venv/bin/python
export DGLBACKEND=pytorch PYTHONPATH=$ROOT; cd $ROOT
for S in 42 43 44; do
  $PY -m fuselinker_plus.train --data kegg50k --config best --encoder pubmedbert --embedding_tag rich --seed $S --gpu 0 \
    --full_1vsall 1 --run_suffix _full1vsall \
    --iterations_stage1a 800 --iterations_stage1b 300 --iterations_stage2 3500 --graph_batch_size 250 \
    --run_dir $CS/runs_trainonly_cur/flpp_seed$S --results_csv $CS/runs_trainonly_cur/results_flpp_cur.csv
done
