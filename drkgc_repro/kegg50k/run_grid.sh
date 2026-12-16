#!/usr/bin/env bash
# DrKGC fine-tuning grid on Kegg50k (paper App. A.5): lr {2e-3, 2e-4} x GCN layers {1, 2} x GCN hidden {128, 256},
# 15 epochs with early stopping on the held-out valid queries (patience 3). Fixed settings follow the README
# WN18RR command: Llama-3-8B, 4-bit (use_quant), bf16, effective batch 8 (4 x grad-accum 2: batch 8 OOMs on 24 GB with the 128k vocab), LoRA r=32 alpha=32 dropout=0.1, seed 3407.
# Each run keeps <run>/checkpoint-best (best valid MRR) and <run>/checkpoint-final.
# usage: bash run_grid.sh [config ...]   (config = lr_layers_hidden, e.g. 2e-4_1_128; default: all 8)
set -u
cd "$(dirname "$0")/drkgc_code"
PY=../../env/venv/bin/python
DATA=../../data/kegg50k
OUT=../../results/kegg50k
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"

CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=(2e-4_1_128 2e-4_1_256 2e-4_2_128 2e-4_2_256 2e-3_1_128 2e-3_1_256 2e-3_2_128 2e-3_2_256)
fi

for cfg in "${CONFIGS[@]}"; do
  IFS=_ read -r LR LAYERS HID <<< "$cfg"
  RUN="$OUT/llama3_lr${LR}_L${LAYERS}_H${HID}"
  if [ -f "$RUN/checkpoint-final/graph_model.bin" ]; then echo "skip $RUN (done)"; continue; fi
  mkdir -p "$RUN"
  echo "=== $(date -Is) start $cfg" | tee -a "$OUT/grid.log"
  $PY main.py --dataset_path "$DATA" --kge_embedding_path "$DATA/entity_embeddings.pt" \
    --model_name_or_path "meta-llama/Meta-Llama-3-8B" --model_type llama --use_quant True --bf16 \
    --output_dir "$RUN" --num_train_epochs 15 --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
    --learning_rate "$LR" --lora_r 32 --lora_alpha 32 --lora_dropout 0.1 \
    --num_rels 9 --gnn_hidden_dim "$HID" --gnn_num_hidden_layers "$LAYERS" --adapter_size 1024 \
    --early_stopping_patience 3 --save_strategy no --logging_steps 50 --report_to none \
    --dataloader_num_workers 4 > "$RUN/train.log" 2>&1
  rc=$?
  echo "=== $(date -Is) end $cfg exit $rc best=$(tail -1 "$RUN/valid_metrics.jsonl" 2>/dev/null)" | tee -a "$OUT/grid.log"
done
