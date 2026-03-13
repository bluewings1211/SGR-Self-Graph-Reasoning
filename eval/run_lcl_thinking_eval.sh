#!/bin/bash
# LCL LoRA Thinking-mode Evaluation
# Runs thinking-mode 200 questions (50 per dataset) for LCL LoRA
# Compares with existing baseline-think and lora-think results
set -e

BASE_GGUF=~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf
LCL_LORA_GGUF=~/models/Qwen3.5-27B-SGR-LCL-lora.gguf
PORT=8090
TAG="lcl-lora-think"
EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="$EVAL_DIR/results"

echo "============================================"
echo "LCL LoRA Thinking-mode Evaluation"
echo "============================================"
echo "Base GGUF: $BASE_GGUF"
echo "LCL LoRA:  $LCL_LORA_GGUF"
echo "Tag:       $TAG"
echo "Mode:      Thinking (50 per dataset = 200 total)"
echo ""

# ── Step 1: Start llama-server with LCL LoRA ──────────────────────────────────

echo "[1/4] Starting llama-server with LCL LoRA..."

pkill -f "llama-server" 2>/dev/null || true
sleep 2

~/llama.cpp/build/bin/llama-server \
    -m "$BASE_GGUF" \
    --lora "$LCL_LORA_GGUF" \
    --host 127.0.0.1 --port $PORT \
    -c 4096 --n-predict 4096 -np 1 \
    > /tmp/llama-server-lcl-think.log 2>&1 &
SERVER_PID=$!

echo "  Server PID: $SERVER_PID"
echo "  Waiting for server to be ready..."

for i in $(seq 1 120); do
    if curl -s http://127.0.0.1:$PORT/health | grep -q "ok"; then
        echo "  Server ready after ${i}s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "  ERROR: Server died. Check /tmp/llama-server-lcl-think.log"
        exit 1
    fi
    sleep 1
done

if ! curl -s http://127.0.0.1:$PORT/health | grep -q "ok"; then
    echo "  ERROR: Server not ready after 120s"
    kill $SERVER_PID 2>/dev/null
    exit 1
fi

# ── Step 2: Run thinking-mode eval ─────────────────────────────────────────────

echo ""
echo "[2/4] Running LPT Benchmark (thinking, 200 questions)..."
echo "  This will take ~60-90 minutes (thinking mode is slower)..."
date

cd "$EVAL_DIR/.."
python3 eval/run_lpt_eval.py \
    --tag "$TAG" \
    --port $PORT \
    --thinking \
    --no-resume \
    --limit 50

echo ""
echo "  Thinking evaluation complete at $(date)"

# ── Step 3: Stop server ───────────────────────────────────────────────────────

echo ""
echo "[3/4] Stopping llama-server..."
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
echo "  Server stopped."

# ── Step 4: Compare results ──────────────────────────────────────────────────

echo ""
echo "[4/4] Comparing results..."

echo ""
echo "=== LCL LoRA-think vs Baseline-think ==="
python3 eval/run_lpt_eval.py \
    --compare "$RESULTS_DIR/baseline-think" "$RESULTS_DIR/$TAG"

echo ""
echo "=== LCL LoRA-think vs Old LoRA-think ==="
python3 eval/run_lpt_eval.py \
    --compare "$RESULTS_DIR/lora-think" "$RESULTS_DIR/$TAG"

echo ""
echo "============================================"
echo "All thinking evaluations complete!"
echo "Results: $RESULTS_DIR/$TAG/"
echo "============================================"
