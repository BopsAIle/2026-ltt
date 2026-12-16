#!/usr/bin/env bash
# DrKGC on the AUTHORS' preprocessed WN18RR (author_data/wn18rr: their candidates, subgraphs, embeddings),
# following the README "Fast Run on WN18RR" commands (paper: MRR 0.716 / H@1 0.654 / H@3 0.757 / H@10 0.813).
# Deviations from the README command, all forced:
#   - --num_rels 11: the released code hard-codes num_rels=4 (PrimeKG); WN18RR subgraphs use relation ids 0..10,
#     so 4 would index out of range. Other GraphEnhancer values keep the code's defaults (128, 1, 1024).
#   - batch 4 x grad-accum 2 instead of batch 8 (batch 8 OOMs on 24 GB); same effective batch.
#   - --save_strategy no: checkpoint-final (saved at train end, as README evaluates) is all we need.
#   - dataloader workers 4; infer.py loads fp16 directly (identical to fp32 + .half()).
# No early stopping (README trains 10 epochs and evaluates checkpoint-final).
set -u
cd "$(dirname "$0")/../kegg50k/drkgc_code"
PY=../../env/venv/bin/python
DATA=../../author_data/wn18rr
OUT=../../results/author_wn18rr/llama3
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
echo "=== $(date -Is) train start" | tee -a "$OUT/../run.log"
$PY main.py --dataset_path "$DATA" --kge_embedding_path "$DATA/entity_embeddings.pt" \
  --model_name_or_path "meta-llama/Meta-Llama-3-8B" --model_type llama --use_quant True --bf16 \
  --output_dir "$OUT" --num_train_epochs 10 --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --learning_rate 2e-4 --lora_r 32 --lora_alpha 32 --lora_dropout 0.1 \
  --num_rels 11 --gnn_hidden_dim 128 --gnn_num_hidden_layers 1 --adapter_size 1024 \
  --save_strategy no --logging_steps 50 --report_to none --dataloader_num_workers 4 > "$OUT/train.log" 2>&1
echo "=== $(date -Is) train exit $?" | tee -a "$OUT/../run.log"
$PY infer.py --dataset_path "$DATA" --kge_embedding_path "$DATA/entity_embeddings.pt" \
  --checkpoint_dir "$OUT/checkpoint-final" --model_name_or_path meta-llama/Meta-Llama-3-8B --model_type llama \
  --num_return_sequences 1 --num_rels 11 --gnn_hidden_dim 128 --gnn_num_hidden_layers 1 --eval_split test \
  > "$OUT/infer_test.log" 2>&1
echo "=== $(date -Is) infer exit $? $(cat "$OUT/metrics_test.txt" 2>/dev/null)" | tee -a "$OUT/../run.log"
