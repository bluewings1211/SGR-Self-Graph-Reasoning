#!/bin/bash
# Merge LCL LoRA into Qwen3.5-27B base model → Qwen3.5-27B-SGR-LCL
#
# Strategy: Use PEFT merge_and_unload() inside Docker (Unsloth env)
# Output: ~/models/Qwen3.5-27B-SGR-LCL/ (safetensors)
#
# Requirements:
#   - Base model: ~/models/Qwen3.5-27B/
#   - LoRA adapter: outputs/qwen3.5-27b-sgr-lcl/phase4/.../best_model/
#   - ~60GB free disk space for merged model
#   - ~70GB RAM for model loading
#
# Post-merge steps:
#   1. Verify merged model with sanity check inference
#   2. Convert to GGUF: python3 ~/llama.cpp/convert_hf_to_gguf.py
#   3. Quantize: ~/llama.cpp/build/bin/llama-quantize

set -e

echo "[0/4] Upgrading transformers + peft for Qwen3.5 support..."
pip install --break-system-packages -q --upgrade "transformers>=4.52" peft 2>&1 | tail -3
# Fallback: install from git if Qwen3.5 still not recognized
python3 -c "from transformers import AutoConfig; AutoConfig.from_pretrained('/workspace/models/Qwen3.5-27B', trust_remote_code=True)" 2>/dev/null || {
    echo "  PyPI version insufficient, installing from git..."
    pip install --break-system-packages -q git+https://github.com/huggingface/transformers.git 2>&1 | tail -3
}

BASE_MODEL="/workspace/models/Qwen3.5-27B"
LORA_PATH="/workspace/sgr/outputs/qwen3.5-27b-sgr-lcl/phase4/SGR-Qwen3.5-27B-LCL-phase4_42_qwen3_5_27b/best_model"
OUTPUT_DIR="/workspace/models/Qwen3.5-27B-SGR-LCL"
MODEL_NAME="Qwen3.5-27B-SGR-LCL"

echo "============================================"
echo "LoRA Merge: $MODEL_NAME"
echo "============================================"
echo "Base:   $BASE_MODEL"
echo "LoRA:   $LORA_PATH"
echo "Output: $OUTPUT_DIR"
echo ""

# Check disk space
FREE_GB=$(df -BG /workspace/models/ | tail -1 | awk '{print $4}' | tr -d 'G')
echo "Free disk space: ${FREE_GB}GB"
if [ "$FREE_GB" -lt 60 ]; then
    echo "ERROR: Need at least 60GB free. Aborting."
    exit 1
fi

# Run merge
python3 - <<'PYTHON'
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = os.environ.get("BASE_MODEL", "/workspace/models/Qwen3.5-27B")
LORA_PATH = os.environ.get("LORA_PATH")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/workspace/models/Qwen3.5-27B-SGR-LCL")

print(f"[1/4] Loading base model: {BASE_MODEL}")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    trust_remote_code=True,
)

print(f"[2/4] Loading LoRA adapter: {LORA_PATH}")
model = PeftModel.from_pretrained(base_model, LORA_PATH)

print("[3/4] Merging LoRA into base model...")
merged_model = model.merge_and_unload()

print(f"[4/4] Saving merged model to: {OUTPUT_DIR}")
merged_model.save_pretrained(OUTPUT_DIR, safe_serialization=True)

# Copy tokenizer
print("Copying tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.save_pretrained(OUTPUT_DIR)

print("")
print("=" * 50)
print(f"Merge complete: {OUTPUT_DIR}")
print(f"Model size: {sum(f.stat().st_size for f in os.scandir(OUTPUT_DIR) if f.is_file()) / 1e9:.1f} GB")
print("=" * 50)
PYTHON

echo ""
echo "Next steps:"
echo "  1. Sanity check: python3 scripts/verify_merged_model.py"
echo "  2. Convert to GGUF:"
echo "     python3 ~/llama.cpp/convert_hf_to_gguf.py $OUTPUT_DIR --outtype bf16"
echo "  3. Quantize:"
echo "     ~/llama.cpp/build/bin/llama-quantize model.gguf model-Q4_K_M.gguf Q4_K_M"
