#!/usr/bin/env bash
# End-to-end check on a tiny slice (32 train / 8 valid / 8 test queries): training with the
# early-stopping callback for 1 epoch, then the original inference script on test.
set -eu
cd "$(dirname "$0")/drkgc_code"
PY=../../env/venv/bin/python
SM=../../data/kegg50k_smoke
OUT=../../results/smoke
mkdir -p "$SM" "$OUT"
$PY - <<'EOF'
import json
D='../../data/kegg50k'; S='../../data/kegg50k_smoke'
for name, n in (('train', 32), ('valid', 8), ('test', 8)):
    json.dump(json.load(open(f'{D}/{name}.json'))[:n], open(f'{S}/{name}.json', 'w'))
EOF
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
$PY main.py --dataset_path "$SM" --kge_embedding_path ../../data/kegg50k/entity_embeddings.pt \
  --model_name_or_path meta-llama/Meta-Llama-3-8B --model_type llama --use_quant True --bf16 \
  --output_dir "$OUT" --num_train_epochs 1 --per_device_train_batch_size 8 --learning_rate 2e-4 \
  --lora_r 32 --lora_alpha 32 --lora_dropout 0.1 --num_rels 9 --gnn_hidden_dim 128 --gnn_num_hidden_layers 1 \
  --early_stopping_patience 3 --save_strategy no --logging_steps 1 --report_to none --dataloader_num_workers 2
$PY infer.py --dataset_path "$SM" --kge_embedding_path ../../data/kegg50k/entity_embeddings.pt \
  --checkpoint_dir "$OUT/checkpoint-best" --model_name_or_path meta-llama/Meta-Llama-3-8B --model_type llama \
  --num_return_sequences 1 --num_rels 9 --gnn_hidden_dim 128 --gnn_num_hidden_layers 1 --eval_split test
