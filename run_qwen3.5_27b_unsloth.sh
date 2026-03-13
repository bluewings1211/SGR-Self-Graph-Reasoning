#!/bin/bash
# SGR × Qwen3.5-27B × Unsloth NF4 QLoRA + flash-linear-attention on DGX Spark
# Memory: 34-58 GB training steady / ~109 GB load peak / 119 GB available
# LoRA: attention + FFN layers (q/k/v/o_proj + gate/up/down_proj)
#
# Note: Base image (dgxspark-latest) ships transformers 4.57.1 which doesn't
# support Qwen3.5 (model_type qwen3_5). We upgrade at runtime.
# TODO: Pin to a newer image once Unsloth ships transformers >= 5.x

set -e

# === DGX Spark unified memory safeguards ===
echo "[pre-flight] Memory status:"
free -h | head -3
echo "[pre-flight] Note: run 'sudo swapoff -a && sudo sh -c \"echo 3 > /proc/sys/vm/drop_caches\"' manually before training if needed"

docker run --gpus all --shm-size=32GB \
  --memory=100g --memory-swap=100g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/Documents/SGR-Self-Graph-Reasoning:/workspace/sgr \
  -v ~/models:/workspace/models \
  --workdir /workspace/sgr \
  --user root \
  --entrypoint bash \
  unsloth/unsloth:dgxspark-latest \
  -c "pip install --break-system-packages --upgrade unsloth unsloth-zoo transformers flash-linear-attention 2>&1 | tail -5 && \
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
    --checkpoint_steps 500 \
    --output_dir ./outputs/qwen3.5-27b-sgr-qlora-fla"
