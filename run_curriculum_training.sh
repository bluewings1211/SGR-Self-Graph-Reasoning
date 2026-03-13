#!/bin/bash
# SGR Logical Curriculum Learning (LCL) — 4-Phase Training on DGX Spark
#
# Phase 1 (LoCM < 6):   360 rows — basic graph structure, 1-2 hop
# Phase 2 (LoCM 6-10):  360 rows — multi-condition, 3-4 hop
# Phase 3 (LoCM 10-15): 272 rows — transition zone
# Phase 4 (LoCM 15-30): 8540 rows — complex multi-hop (outliers > 30 excluded)
#
# Each phase starts from the previous phase's best checkpoint.
# Usage:
#   ./run_curriculum_training.sh              # Run all 4 phases
#   ./run_curriculum_training.sh --phase 2    # Start from phase 2 (requires phase 1 checkpoint)
#   ./run_curriculum_training.sh --build-only # Only build datasets, skip training

set -e

# ── Configuration ──────────────────────────────────────────────────────────────

PROJECT_NAME="SGR-Qwen3.5-27B-LCL"
MODEL_NAME="qwen3_5_27b"
OUTPUT_BASE="./outputs/qwen3.5-27b-sgr-lcl"
SEED=42

# Common training params
# bs=1 + grad_steps=8 = effective batch 8 (same as bs=2 + grad_steps=4)
# Reduced from bs=2 to avoid OOM on longer Phase 2+ sequences
BATCH_SIZE=1
EVAL_BATCH_SIZE=1
LEARNING_RATE=2e-5
WEIGHT_DECAY=0.01
GRAD_STEPS=8
WARMUP=0.05
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
LORA_TARGETS="q_proj k_proj v_proj o_proj gate_proj up_proj down_proj"
MAX_TXT_LEN=2048
MAX_NEW_TOKENS=1024
CHECKPOINT_STEPS=200

# Per-phase config: epochs, patience, dataset
declare -A PHASE_EPOCHS=( [1]=5 [2]=5 [3]=3 [4]=3 )
declare -A PHASE_PATIENCE=( [1]=3 [2]=3 [3]=2 [4]=2 )
declare -A PHASE_DATASET=( [1]="phase1" [2]="phase1+phase2" [3]="phase1+phase2+phase3" [4]="phase1+phase2+phase3+phase4" )

# ── Parse arguments ────────────────────────────────────────────────────────────

START_PHASE=1
BUILD_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --phase) START_PHASE="$2"; shift 2 ;;
        --build-only) BUILD_ONLY=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Step 0: Build curriculum datasets ──────────────────────────────────────────

echo "============================================"
echo "Step 0: Building curriculum datasets"
echo "============================================"

# Build outside docker (needs access to COG vault curriculum data)
python3 data/build_curriculum_dataset.py

if [ "$BUILD_ONLY" = true ]; then
    echo "Build complete. Exiting (--build-only)."
    exit 0
fi

# ── Pre-flight checks ─────────────────────────────────────────────────────────

echo ""
echo "============================================"
echo "Pre-flight: Memory status"
echo "============================================"
free -h | head -3
echo ""
echo "[!] Ensure you have run:"
echo "    sudo swapoff -a"
echo "    sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'"
echo ""

# ── Phase training loop ───────────────────────────────────────────────────────

for PHASE in 1 2 3 4; do
    if [ "$PHASE" -lt "$START_PHASE" ]; then
        echo "[Phase $PHASE] Skipping (start_phase=$START_PHASE)"
        continue
    fi

    EPOCHS=${PHASE_EPOCHS[$PHASE]}
    PATIENCE=${PHASE_PATIENCE[$PHASE]}
    DATASET=${PHASE_DATASET[$PHASE]}
    PHASE_OUTPUT="${OUTPUT_BASE}/phase${PHASE}"

    echo ""
    echo "============================================"
    echo "Phase $PHASE: dataset=$DATASET epochs=$EPOCHS patience=$PATIENCE"
    echo "Output: $PHASE_OUTPUT"
    echo "============================================"

    # Cross-phase warm start: load LoRA from previous phase's best checkpoint
    INIT_LORA_ARG=""
    if [ "$PHASE" -gt 1 ]; then
        PREV_PHASE=$((PHASE - 1))
        PREV_OUTPUT="${OUTPUT_BASE}/phase${PREV_PHASE}"
        # Find best checkpoint from previous phase (look for best_model or latest epoch)
        BEST_CKPT=$(find "$PREV_OUTPUT" -name "best_model" -type d 2>/dev/null | head -1)
        if [ -z "$BEST_CKPT" ]; then
            BEST_CKPT=$(find "$PREV_OUTPUT" -name "checkpoint-epoch-*" -type d 2>/dev/null | sort -V | tail -1)
        fi
        if [ -n "$BEST_CKPT" ]; then
            echo "[Phase $PHASE] Warm start from phase $PREV_PHASE: $BEST_CKPT"
            INIT_LORA_ARG="--init_lora_from $BEST_CKPT"
        else
            echo "[Phase $PHASE] WARNING: No checkpoint found from phase $PREV_PHASE!"
            echo "  Expected at: $PREV_OUTPUT"
            exit 1
        fi
    fi

    docker run --gpus all --shm-size=32GB \
      --memory=100g --memory-swap=100g \
      --ulimit memlock=-1 --ulimit stack=67108864 \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -v ~/Documents/SGR-Self-Graph-Reasoning:/workspace/sgr \
      -v ~/models:/workspace/models \
      --workdir /workspace/sgr \
      --user root \
      --entrypoint bash \
      unsloth/unsloth:dgxspark-latest \
      -c "pip install --break-system-packages --upgrade unsloth unsloth-zoo transformers flash-linear-attention 2>&1 | tail -5 && \
      python -u train.py \
        --project_name ${PROJECT_NAME}-phase${PHASE} \
        --llm_model_name $MODEL_NAME \
        --dataset_name $DATASET \
        --mode True \
        --num_epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --eval_batch_size $EVAL_BATCH_SIZE \
        --learning_rate $LEARNING_RATE \
        --weight_decay $WEIGHT_DECAY \
        --grad_steps $GRAD_STEPS \
        --patience $PATIENCE \
        --warmup $WARMUP \
        --lora_r $LORA_R \
        --lora_alpha $LORA_ALPHA \
        --lora_dropout $LORA_DROPOUT \
        --lora_target_modules $LORA_TARGETS \
        --max_txt_len $MAX_TXT_LEN \
        --max_new_tokens $MAX_NEW_TOKENS \
        --checkpoint_steps $CHECKPOINT_STEPS \
        --output_dir $PHASE_OUTPUT \
        $INIT_LORA_ARG"

    echo "[Phase $PHASE] Complete."
done

echo ""
echo "============================================"
echo "All phases complete!"
echo "Final model: ${OUTPUT_BASE}/phase4/"
echo "============================================"
