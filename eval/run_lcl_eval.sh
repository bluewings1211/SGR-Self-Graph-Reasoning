#!/bin/bash
# LCL LoRA LPT Benchmark Evaluation
# Runs skip-think 3000 questions for LCL LoRA, then compares with existing results
#
# Prerequisites: baseline and old lora results already in eval/results/
# Existing results: baseline/ (76.2%), lora/ (70.5%)

set -e

BASE_GGUF=~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf
LCL_LORA_GGUF=~/models/Qwen3.5-27B-SGR-LCL-lora.gguf
PORT=8090
TAG="lcl-lora"
EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="$EVAL_DIR/results"

echo "============================================"
echo "LCL LoRA LPT Benchmark Evaluation"
echo "============================================"
echo "Base GGUF: $BASE_GGUF"
echo "LCL LoRA:  $LCL_LORA_GGUF"
echo "Tag:       $TAG"
echo ""

# ── Step 1: Start llama-server with LCL LoRA ──────────────────────────────────

echo "[1/4] Starting llama-server with LCL LoRA..."

# Kill any existing llama-server
pkill -f "llama-server" 2>/dev/null || true
sleep 2

~/llama.cpp/build/bin/llama-server \
    -m "$BASE_GGUF" \
    --lora "$LCL_LORA_GGUF" \
    --host 127.0.0.1 --port $PORT \
    -c 4096 -np 1 \
    > /tmp/llama-server-lcl.log 2>&1 &
SERVER_PID=$!

echo "  Server PID: $SERVER_PID"
echo "  Waiting for server to be ready..."

# Health check polling
for i in $(seq 1 120); do
    if curl -s http://127.0.0.1:$PORT/health | grep -q "ok"; then
        echo "  Server ready after ${i}s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "  ERROR: Server died. Check /tmp/llama-server-lcl.log"
        exit 1
    fi
    sleep 1
done

# Final check
if ! curl -s http://127.0.0.1:$PORT/health | grep -q "ok"; then
    echo "  ERROR: Server not ready after 120s"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

# ── Step 2: Run LPT eval (skip-think, 3000 questions) ─────────────────────────

echo ""
echo "[2/4] Running LPT Benchmark (skip-think, 3000 questions)..."
echo "  This will take ~20-25 minutes..."

cd "$EVAL_DIR/.."
python3 eval/run_lpt_eval.py \
    --tag "$TAG" \
    --port $PORT

echo ""
echo "  Skip-think evaluation complete."

# ── Step 3: Stop server ───────────────────────────────────────────────────────

echo ""
echo "[3/4] Stopping llama-server..."
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
echo "  Server stopped."

# ── Step 4: Compare results ──────────────────────────────────────────────────

echo ""
echo "[4/4] Comparing results..."

# LCL LoRA vs Baseline
echo ""
echo "=== LCL LoRA vs Baseline ==="
python3 eval/run_lpt_eval.py \
    --compare "$RESULTS_DIR/baseline" "$RESULTS_DIR/$TAG"

# LCL LoRA vs Old LoRA
echo ""
echo "=== LCL LoRA vs Old LoRA ==="
python3 eval/run_lpt_eval.py \
    --compare "$RESULTS_DIR/lora" "$RESULTS_DIR/$TAG"

echo ""
echo "============================================"
echo "All evaluations complete!"
echo "Results: $RESULTS_DIR/$TAG/"
echo "============================================"
