"""Manual LoRA merge: directly apply LoRA A/B matrices to base model weights.

Bypasses PEFT's merge_and_unload() which has key mapping issues with
Qwen3.5's language_model prefix.

Formula: W_merged = W_base + (B @ A) * (alpha / r)
"""
import os
import json
import shutil
import torch
import safetensors.torch as st
from pathlib import Path

BASE_DIR = Path(os.environ.get("BASE_MODEL", "/workspace/models/Qwen3.5-27B"))
LORA_DIR = Path(os.environ.get("LORA_PATH", ""))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/workspace/models/Qwen3.5-27B-SGR-LCL"))

def main():
    # Load adapter config
    with open(LORA_DIR / "adapter_config.json") as f:
        adapter_cfg = json.load(f)
    r = adapter_cfg["r"]
    alpha = adapter_cfg["lora_alpha"]
    scaling = alpha / r
    print(f"LoRA config: r={r}, alpha={alpha}, scaling={scaling}")

    # Load adapter weights
    print("Loading adapter weights...")
    adapter = st.load_file(str(LORA_DIR / "adapter_model.safetensors"))

    # Build LoRA pairs: base_key -> (A, B)
    lora_pairs = {}
    for key in adapter:
        if ".lora_A.weight" in key:
            # Extract base weight key:
            # base_model.model.model.language_model.layers.X.module.lora_A.weight
            # -> model.language_model.layers.X.module.weight
            base_key = key.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")
            b_key = key.replace(".lora_A.weight", ".lora_B.weight")
            if b_key in adapter:
                lora_pairs[base_key] = (adapter[key], adapter[b_key])

    print(f"Found {len(lora_pairs)} LoRA pairs to merge")
    if not lora_pairs:
        print("ERROR: No LoRA pairs found!")
        return 1

    # Show sample mappings
    for k in list(lora_pairs.keys())[:3]:
        A, B = lora_pairs[k]
        print(f"  {k}: A={list(A.shape)}, B={list(B.shape)}")

    # Load base model index
    with open(BASE_DIR / "model.safetensors.index.json") as f:
        base_index = json.load(f)

    # Group LoRA pairs by shard
    shard_to_keys = {}
    missing = []
    for base_key in lora_pairs:
        shard = base_index["weight_map"].get(base_key)
        if shard:
            shard_to_keys.setdefault(shard, []).append(base_key)
        else:
            missing.append(base_key)

    if missing:
        print(f"WARNING: {len(missing)} LoRA keys not found in base model:")
        for k in missing[:5]:
            print(f"  {k}")

    print(f"\nMerging across {len(shard_to_keys)} shards...")

    # Process each shard
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    new_weight_map = {}

    shards = sorted(set(base_index["weight_map"].values()))
    for i, shard_name in enumerate(shards):
        print(f"  [{i+1}/{len(shards)}] {shard_name}...")
        shard_data = st.load_file(str(BASE_DIR / shard_name))

        # Apply LoRA to relevant keys
        modified = 0
        if shard_name in shard_to_keys:
            for base_key in shard_to_keys[shard_name]:
                A, B = lora_pairs[base_key]
                W = shard_data[base_key]
                # W_merged = W + (B @ A) * scaling
                delta = (B.float() @ A.float()) * scaling
                shard_data[base_key] = (W.float() + delta).to(W.dtype)
                modified += 1

        # Save shard
        out_shard = OUTPUT_DIR / shard_name
        st.save_file(shard_data, str(out_shard))

        # Track weight map
        for key in shard_data:
            new_weight_map[key] = shard_name

        if modified:
            print(f"    -> Merged {modified} LoRA weights")

    # Save index
    new_index = {
        "metadata": base_index.get("metadata", {}),
        "weight_map": new_weight_map,
    }
    with open(OUTPUT_DIR / "model.safetensors.index.json", "w") as f:
        json.dump(new_index, f, indent=2)

    # Copy config files
    for fname in ["config.json", "generation_config.json", "tokenizer.json",
                  "tokenizer_config.json", "chat_template.jinja"]:
        src = BASE_DIR / fname
        if src.exists():
            shutil.copy2(src, OUTPUT_DIR / fname)

    # Also copy from adapter dir (may have updated tokenizer)
    for fname in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        src = LORA_DIR / fname
        if src.exists():
            shutil.copy2(src, OUTPUT_DIR / fname)

    print(f"\nMerge complete: {OUTPUT_DIR}")
    total_size = sum(f.stat().st_size for f in OUTPUT_DIR.iterdir() if f.is_file())
    print(f"Total size: {total_size / 1e9:.1f} GB")
    print(f"LoRA pairs merged: {len(lora_pairs) - len(missing)}")
    return 0


if __name__ == "__main__":
    exit(main())
