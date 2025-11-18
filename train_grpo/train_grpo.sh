#!/bin/bash
set -euo pipefail

if [ "$#" -ne 10 ]; then
  echo "Usage: $0 <dataset_type> <ratio> <data_type> <input_len> <output_len> <x_start> <x_end> <y_start> <y_end> <base_model>"
  exit 1
fi

map_dataset() {
  case "$1" in
    Milan|milan) echo "Milan" ;;
    Trentino|trentino) echo "Trentino" ;;
    *) echo "Error: dataset_type must be Milan or Trentino" >&2; exit 1 ;;
  esac
}

DATASET_TYPE=$(map_dataset "$1")
RATIO=$2
DATA_CHANNEL=$3
INPUT_LEN=$4
OUTPUT_LEN=$5
X_START=$6
X_END=$7
Y_START=$8
Y_END=$9
BASE_MODEL=${10}

SCRIPT_DIR=$(cd -- "$(dirname "$0")" && pwd)
ROOT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
PT_DIR="$ROOT_DIR/data/processed"
TRAIN_PT="$PT_DIR/${DATASET_TYPE}_train.pt"
VAL_PT="$PT_DIR/${DATASET_TYPE}_val.pt"
DATASET_SCRIPT="$SCRIPT_DIR/dataset_grpo_single.py"
DATA_DIR="$SCRIPT_DIR/datasets"
TRAIN_JSON="$DATA_DIR/${DATASET_TYPE}_train.jsonl"
VAL_JSON="$DATA_DIR/${DATASET_TYPE}_val.jsonl"
OUTPUT_DIR="$SCRIPT_DIR/output/grpo_default"
PLUGIN_PATH="$SCRIPT_DIR/grpo_reward.py"

mkdir -p "$DATA_DIR" "$OUTPUT_DIR"
rm -f "$TRAIN_JSON" "$VAL_JSON"

python "$DATASET_SCRIPT" \
  --input_pt "$TRAIN_PT" \
  --ratio "$RATIO" \
  --output "$TRAIN_JSON" \
  --data_type "$DATA_CHANNEL" \
  --input_len "$INPUT_LEN" \
  --output_len "$OUTPUT_LEN" \
  --x_start "$X_START" \
  --x_end "$X_END" \
  --y_start "$Y_START" \
  --y_end "$Y_END"

python "$DATASET_SCRIPT" \
  --input_pt "$VAL_PT" \
  --ratio 1.0 \
  --output "$VAL_JSON" \
  --data_type "$DATA_CHANNEL" \
  --input_len "$INPUT_LEN" \
  --output_len "$OUTPUT_LEN" \
  --x_start "$X_START" \
  --x_end "$X_END" \
  --y_start "$Y_START" \
  --y_end "$Y_END"

export NPROC_PER_NODE=1
export NCCL_P2P_DISABLE=1
export MAX_PIXELS=1003520
export MODELSCOPE_CACHE=~/autodl-tmp/switch_cache
export HF_HOME=~/autodl-tmp/switch_cache/huggingface

VAL_LIMIT="${VAL_JSON}#1000"
SWANLAB_PROJECT="${DATASET_TYPE}_grpo"

swift rlhf \
  --rlhf_type grpo \
  --model "$BASE_MODEL" \
  --dataset "$TRAIN_JSON" \
  --val_dataset "$VAL_LIMIT" \
  --num_train_epochs 1 \
  --swanlab_project "$SWANLAB_PROJECT" \
  --train_type lora --lora_rank 64 --lora_alpha 128 \
  --quant_bits 4 --quant_method bnb \
  --train_type lora --target_modules all-linear EMBEDDING --modules_to_save EMBEDDING lm_head \
  --num_generations 4 \
  --per_device_train_batch_size 32 \
  --gradient_accumulation_steps 1 \
  --max_completion_length 382 \
  --per_device_eval_batch_size 32 \
  --learning_rate 5e-6 \
  --vit_lr 1e-7 \
  --torch_dtype bfloat16 \
  --eval_strategy steps --eval_steps 200 \
  --save_strategy steps --save_steps 200 \
  --eval_on_start false \
  --save_total_limit 10 \
  --report_to swanlab \
  --logging_steps 1 \
  --log_completions true \
  --log_entropy true \
  --attn_impl flash_attn \
  --dataset_shuffle true \
  --train_dataloader_shuffle true \
  --val_dataset_shuffle true \
  --data_seed 42 \
  --output_dir "$OUTPUT_DIR" \
  --external_plugins "$PLUGIN_PATH" \
  --reward_funcs trafficReward nrmse_monitor mse_monitor mae_monitor nmse_monitor nmae_monitor nrmae_monitor ctx_saver \
  --reward_weights 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
