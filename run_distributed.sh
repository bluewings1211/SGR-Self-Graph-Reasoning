#!/bin/bash
# 雙節點 DGX Spark DeepSpeed ZeRO-3 訓練
# Qwen3-Coder-Next 80B (MoE 512 experts) FP16 分片

set -euo pipefail

# NCCL 環境變數（200GbE RDMA 直連）
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=enp1s0f1np1,enp1s0f0np0
export NCCL_NET_GDR_LEVEL=5
export NCCL_DEBUG=INFO

# DeepSpeed 多節點啟動
deepspeed --hostfile=hostfile \
  --master_addr=169.254.137.70 \
  --master_port=29500 \
  --ssh_port=22 \
  train.py \
    --deepspeed ds_config_zero3.json \
    --llm_model_name qwen3_coder_next \
    --lora_r 64 --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --batch_size 1 --grad_steps 16 \
    --num_epochs 1 \
    --learning_rate 2e-5 \
    --output_dir ./outputs/qwen3_sgr_lora
