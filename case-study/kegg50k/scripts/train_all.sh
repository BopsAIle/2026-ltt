#!/usr/bin/env bash
# Case study #3 retrain (2026-12-04): FL++ best config (same hyper-parameters as
# fuselinker_plus/runs/kegg50k/best_pubmedbert_rich/seed*_full1vsall) on kegg50k_all
# (train = Kegg50k train+valid+test). Outputs only under case-study/kegg50k/runs_all/.
set -euo pipefail
ROOT=/home/anhlq/Documents/2026-ltt
CS=$ROOT/case-study/kegg50k
PY=$ROOT/FuseLinker2026/.venv/bin/python
export DGLBACKEND=pytorch PYTHONPATH=$ROOT
cd $ROOT
for S in 42 43 44; do
  $PY -m fuselinker_plus.train \
    --data $CS/data_all/kegg50k_all --config best --encoder pubmedbert --embedding_tag rich --seed $S --gpu 0 \
    --full_1vsall 1 --run_suffix _full1vsall \
    --iterations_stage1a 800 --iterations_stage1b 300 --iterations_stage2 3500 --graph_batch_size 250 \
    --run_dir $CS/runs_all/flpp_seed$S --results_csv $CS/runs_all/results_flpp_all.csv
done
