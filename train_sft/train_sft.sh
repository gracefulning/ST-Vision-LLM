#!/bin/bash
set -euo pipefail

if [ "$#" -ne 10 ]; then
  echo "Usage: $0 <dataset_type> <ratio> <data_type> <input_len> <output_len> <x_start> <x_end> <y_start> <y_end> <base_model>"
  exit 1
fi

data_type_map() {
  local key="$1"
  case "$key" in
    Milan|milan)
      echo "Milan"
      ;;
    Trentino|trentino)
      echo "Trentino"
      ;;
    *)
      echo "Error: dataset_type must be Milan or Trentino" >&2
      exit 1
      ;;
  esac
}

DATASET_TYPE=$(data_type_map "$1")
RATIO=$2
DATA_CHANNEL=$3
INPUT_LEN=$4
OUTPUT_LEN=$5
X_START=$6
X_END=$7
Y_START=$8
Y_END=$9
BASE_MODEL=${10}

PT_DIR="$(cd -- "$(dirname "$0")" && pwd)/../data/processed"
TRAIN_PT="$PT_DIR/${DATASET_TYPE}_train.pt"
VAL_PT="$PT_DIR/${DATASET_TYPE}_val.pt"
DATA_DIR="$(cd -- "$(dirname "$0")" && pwd)/datasets"
TRAIN_JSON="$DATA_DIR/${DATASET_TYPE}_train.jsonl"
VAL_JSON="$DATA_DIR/${DATASET_TYPE}_val.jsonl"
OUTPUT_DIR="$(cd -- "$(dirname "$0")" && pwd)/sft"

MAX_STEPS=600
SAVE_EVAL_STEPS=300

mkdir -p "$DATA_DIR" "$OUTPUT_DIR"
rm -f "$TRAIN_JSON" "$VAL_JSON"

python "$(dirname "$0")/dataset_sft_single.py" \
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

python "$(dirname "$0")/dataset_sft_single.py" \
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
export FP15_TOKENIZER_PATH=/root/autodl-tmp/traffic-llm/output/Saves/qwenvl-7B-numtoken-math

swift sft \
  --model "$BASE_MODEL" \
  --model_type qwen2_5_vl \
  --train_type lora --target_modules all-linear EMBEDDING --modules_to_save EMBEDDING lm_head\
  --dataset "$TRAIN_JSON" \
  --val_dataset "$VAL_JSON" \
  --torch_dtype bfloat16 \
  --max_length 4096 \
  --per_device_train_batch_size 32 \
  --gradient_accumulation_steps 1 \
  --max_steps "$MAX_STEPS" \
  --output_dir "$OUTPUT_DIR" \
  --add_version false \
  --eval_strategy steps --eval_steps "$SAVE_EVAL_STEPS" \
  --save_strategy steps --save_steps "$SAVE_EVAL_STEPS" \
  --dataloader_num_workers 32 \
  --dataloader_pin_memory true \
  --report_to swanlab \
  --swanlab_project "${DATASET_TYPE}_sft" \
  --logging_steps 1\
  --freeze_vit false --freeze_llm false --freeze_aligner false\
  --lr_scheduler_type cosine --warmup_ratio 0.01\
  --learning_rate 2e-4\
  --lora_rank 64 --lora_alpha 128\
  --quant_bits 4 --quant_method bnb \
  --vit_lr 1e-5\
  --use_liger_kernel true\
  --max_grad_norm 1.0\
  --weight_decay 0.01
