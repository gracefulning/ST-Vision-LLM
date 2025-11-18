#!/bin/bash
export MAX_PIXELS=1003520

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE1_DATASET="$SCRIPT_DIR/stage1_train.jsonl"
STAGE2_DATASET="$SCRIPT_DIR/stage2_train.jsonl"
STAGE2_VAL="$SCRIPT_DIR/stage2_val.jsonl"
NEWTOKENS="$SCRIPT_DIR/newtokens.txt"
STAGE1_OUTPUT="$SCRIPT_DIR/output_stage1"
STAGE2_OUTPUT="$SCRIPT_DIR/output_stage2"
MODEL="Qwen/Qwen2.5-VL-3B-Instruct"

swift sft \
  --model "$MODEL" \
  --model_type qwen2_5_vl \
  --train_type full \
  --freeze_parameters_ratio 1 \
  --trainable_parameters model.language_model.embed_tokens lm_head\
  --dataset "$STAGE1_DATASET" \
  --torch_dtype bfloat16 \
  --max_length 4096 \
  --per_device_train_batch_size 256 \
  --gradient_accumulation_steps 1 \
  --num_train_epochs 3 \
  --eval_strategy steps --eval_steps 2000 \
  --save_strategy steps --save_steps 2000 \
  --dataloader_num_workers 32 \
  --dataloader_pin_memory true \
  --report_to swanlab \
  --swanlab_project swift-robot-stage1 \
  --logging_steps 1\
  --lr_scheduler_type cosine --warmup_ratio 0.01\
  --learning_rate 2e-4\
  --use_liger_kernel true\
  --init_strategy kaiming_uniform\
  --max_grad_norm 1.0\
  --weight_decay 0 \
  --new_special_tokens "$NEWTOKENS" \
  --output_dir "$STAGE1_OUTPUT" \
  --add_version false

# Use the latest stage1 checkpoint as the base for stage2 fine-tuning
STAGE1_CKPT=$(ls -td "$STAGE1_OUTPUT"/checkpoint-* 2>/dev/null | head -n 1)
if [ -z "$STAGE1_CKPT" ]; then
  STAGE1_CKPT="$STAGE1_OUTPUT"
fi

swift sft \
  --model "$STAGE1_CKPT" \
  --model_type qwen2_5_vl \
  --train_type full \
  --freeze_parameters_ratio 1 \
  --trainable_parameters model.language_model.embed_tokens lm_head\
  --dataset "$STAGE2_DATASET" \
  --val_dataset "$STAGE2_VAL" \
  --torch_dtype bfloat16 \
  --max_length 4096 \
  --per_device_train_batch_size 128 \
  --gradient_accumulation_steps 1 \
  --num_train_epochs 3 \
  --eval_strategy steps --eval_steps 2000 \
  --save_strategy steps --save_steps 2000 \
  --dataloader_num_workers 32 \
  --dataloader_pin_memory true \
  --report_to swanlab \
  --swanlab_project swift-robot-stage2 \
  --logging_steps 1\
  --lr_scheduler_type cosine --warmup_ratio 0.01\
  --learning_rate 2e-4\
  --use_liger_kernel true\
  --init_strategy kaiming_uniform\
  --max_grad_norm 1.0\
  --weight_decay 0 \
  --output_dir "$STAGE2_OUTPUT" \
  --add_version false
