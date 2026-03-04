#!/bin/bash
# SGR × Qwen3.5-27B × Unsloth BF16 LoRA on DGX Spark
# Expected VRAM: ~56 GB / 119 GB available
# LoRA: attention + FFN layers (q/k/v/o_proj + gate/up/down_proj)
#
# Note: Base image (dgxspark-latest) ships transformers 4.57.1 which doesn't
# support Qwen3.5 (model_type qwen3_5). We upgrade at runtime.
# TODO: Pin to a newer image once Unsloth ships transformers >= 5.x

docker run --gpus all --shm-size=32GB \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/Documents/SGR-Self-Graph-Reasoning:/workspace/sgr \
  -v ~/models:/workspace/models \
  --workdir /workspace/sgr \
  --entrypoint bash \
  unsloth/unsloth:dgxspark-latest \
  -c "pip install --break-system-packages --upgrade unsloth unsloth-zoo transformers 2>&1 | tail -3 && \
  python -u train.py \
    --project_name SGR-Qwen3.5-27B-Unsloth \
    --llm_model_name qwen3_5_27b \
    --dataset_name logiqa \
    --mode True \
    --num_epochs 3 \
    --batch_size 2 \
    --eval_batch_size 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --grad_steps 4 \
    --patience 2 \
    --warmup 0.05 \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --max_txt_len 2048 \
    --max_new_tokens 1024 \
    --output_dir ./outputs/qwen3.5-27b-sgr-unsloth"
