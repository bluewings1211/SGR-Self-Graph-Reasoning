#!/bin/bash
# SGR Training: Qwen3.5-27B with QLoRA 4-bit on single DGX Spark node
# Estimated memory: ~28-36 GB / 128 GB available
# LoRA: attention layers only (q_proj, k_proj, v_proj, o_proj)

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train.py \
    --project_name "SGR-Qwen3.5-27B" \
    --llm_model_name qwen3_5_27b \
    --dataset_name logiqa \
    --mode True \
    --num_epochs 3 \
    --batch_size 1 \
    --eval_batch_size 1 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --grad_steps 8 \
    --patience 2 \
    --warmup 0.05 \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target_modules q_proj k_proj v_proj o_proj \
    --max_txt_len 2048 \
    --max_new_tokens 1024 \
    --output_dir ./outputs/qwen3.5-27b-sgr
