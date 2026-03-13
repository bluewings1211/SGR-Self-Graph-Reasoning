#!/bin/bash
# Launch Docker container to run LoRA merge
# Usage: bash scripts/run_merge.sh
set -e

LORA_PATH="outputs/qwen3.5-27b-sgr-lcl/phase4/SGR-Qwen3.5-27B-LCL-phase4_42_qwen3_5_27b/best_model"

echo "Starting LoRA merge in Docker..."
docker run --gpus all --shm-size=32GB \
    --memory=100g --memory-swap=100g \
    -v ~/Documents/SGR-Self-Graph-Reasoning:/workspace/sgr \
    -v ~/models:/workspace/models \
    -e BASE_MODEL="/workspace/models/Qwen3.5-27B" \
    -e LORA_PATH="/workspace/sgr/$LORA_PATH" \
    -e OUTPUT_DIR="/workspace/models/Qwen3.5-27B-SGR-LCL" \
    -w /workspace/sgr \
    --entrypoint python3 \
    unsloth/unsloth:dgxspark-latest \
    scripts/merge_lora_manual.py
