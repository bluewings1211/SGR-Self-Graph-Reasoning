#!/bin/bash
set -e
cd /home/jeff/Documents/SGR-Self-Graph-Reasoning

echo "=== Phase 1: Start baseline server ==="
~/llama.cpp/build/bin/llama-server \
  -m ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8090 \
  -c 4096 --n-predict 4096 -np 1 &
SERVER_PID=$!

echo "Waiting for baseline server to load..."
for i in $(seq 1 120); do
  if curl -s http://127.0.0.1:8090/health 2>/dev/null | grep -q '"ok"'; then
    echo "Baseline server ready after ${i}s"
    break
  fi
  sleep 1
done

echo ""
echo "=== Phase 2: Baseline-think evaluation ==="
date
python3 eval/run_lpt_eval.py --tag baseline-think --port 8090 --thinking --no-resume --limit 50
echo "Baseline-think done at $(date)"

echo ""
echo "=== Phase 3: Switch to LoRA server ==="
kill $SERVER_PID 2>/dev/null || true
sleep 5

~/llama.cpp/build/bin/llama-server \
  -m ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
  --lora ~/models/Qwen3.5-27B-SGR-lora.gguf \
  --host 127.0.0.1 --port 8090 \
  -c 4096 --n-predict 4096 -np 1 &
SERVER_PID=$!

echo "Waiting for LoRA server to load..."
for i in $(seq 1 120); do
  if curl -s http://127.0.0.1:8090/health 2>/dev/null | grep -q '"ok"'; then
    echo "LoRA server ready after ${i}s"
    break
  fi
  sleep 1
done

echo ""
echo "=== Phase 4: LoRA-think evaluation ==="
date
python3 eval/run_lpt_eval.py --tag lora-think --port 8090 --thinking --no-resume --limit 50
echo "LoRA-think done at $(date)"

echo ""
echo "=== Phase 5: Comparison ==="
python3 eval/run_lpt_eval.py --compare eval/results/baseline-think eval/results/lora-think

echo ""
echo "=== All done! ==="
date

# Clean up server
kill $SERVER_PID 2>/dev/null || true
