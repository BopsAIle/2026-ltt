#!/usr/bin/env bash
# After the grid: pick the config with the best held-out valid MRR (best epoch, from valid_metrics.jsonl),
# then run the original inference script (infer.py) once on the full test set with its checkpoint-best.
set -eu
cd "$(dirname "$0")/drkgc_code"
PY=../../env/venv/bin/python
DATA=../../data/kegg50k
OUT=../../results/kegg50k
BEST=$($PY - <<'EOF'
import json, glob, os
rows = []
for f in glob.glob('../../results/kegg50k/llama3_*/valid_metrics.jsonl'):
    ms = [json.loads(l) for l in open(f)]
    b = max(ms, key=lambda m: m['mrr'])
    rows.append((b['mrr'], os.path.dirname(f), b['epoch'], len(ms)))
rows.sort(reverse=True)
with open('../../results/kegg50k/grid_summary.tsv', 'w') as g:
    g.write('run\tbest_valid_mrr\tbest_epoch\tepochs_evaluated\n')
    for m, d, e, n in rows:
        g.write(f'{os.path.basename(d)}\t{m:.4f}\t{e}\t{n}\n')
print(rows[0][1])
EOF
)
NAME=$(basename "$BEST"); LAYERS=$(echo "$NAME" | sed -E 's/.*_L([0-9]+)_H.*/\1/'); HID=$(echo "$NAME" | sed -E 's/.*_H([0-9]+)$/\1/')
echo "best config: $NAME (layers $LAYERS hidden $HID)" | tee -a "$OUT/grid.log"
$PY infer.py --dataset_path "$DATA" --kge_embedding_path "$DATA/entity_embeddings.pt" \
  --checkpoint_dir "$BEST/checkpoint-best" --model_name_or_path meta-llama/Meta-Llama-3-8B --model_type llama \
  --num_return_sequences 1 --num_rels 9 --gnn_hidden_dim "$HID" --gnn_num_hidden_layers "$LAYERS" --eval_split test \
  > "$BEST/infer_test.log" 2>&1
cat "$BEST/metrics_test.txt" | tee -a "$OUT/grid.log"
