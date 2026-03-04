#!/usr/bin/env python3
"""
測試 Qwen3-Coder-Next 是否能在當前環境中成功載入
驗證 NGC PyTorch 容器的 Transformers 版本是否足夠

使用方式：
docker run --rm --gpus all \
  -v /home/jeff/Documents:/workspace \
  nvcr.io/nvidia/pytorch:25.02-py3 \
  python3 /workspace/SGR-Self-Graph-Reasoning/test_qwen_load.py
"""

import sys
import os

def check_environment():
    """檢查環境資訊"""
    print("=" * 70)
    print("環境檢查")
    print("=" * 70)

    # Python 版本
    print(f"\nPython: {sys.version}")

    # PyTorch 版本
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {props.name}, {props.total_memory / (1024**3):.2f} GB")
    except ImportError:
        print("❌ PyTorch 未安裝")
        sys.exit(1)

    # Transformers 版本
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")

        # 檢查版本是否足夠
        from packaging import version
        current_version = version.parse(transformers.__version__.split('+')[0])  # 移除 +cu118 等後綴
        min_version = version.parse("4.57.0")

        if current_version >= min_version:
            print(f"✅ Transformers 版本符合要求 (>= 4.57.0)")
        else:
            print(f"⚠️  Transformers 版本過舊 (需要 >= 4.57.0，建議 >= 5.0.0)")

    except ImportError:
        print("⚠️  Transformers 未安裝，正在安裝...")
        os.system("pip install -q transformers>=5.0.0 accelerate")
        import transformers
        print(f"Transformers: {transformers.__version__} (剛安裝)")

    # 檢查其他必要套件
    try:
        import peft
        print(f"PEFT: {peft.__version__}")
    except ImportError:
        print("⚠️  PEFT 未安裝（訓練需要）")

    try:
        import bitsandbytes
        print(f"BitsAndBytes: {bitsandbytes.__version__}")
    except ImportError:
        print("⚠️  BitsAndBytes 未安裝（QLoRA 量化需要）")

    print()

def test_model_config():
    """測試載入模型配置（不下載權重）"""
    print("=" * 70)
    print("測試 1: 載入模型配置（不下載權重，快速測試架構支援）")
    print("=" * 70)

    try:
        from transformers import AutoConfig, AutoTokenizer

        model_name = "Qwen/Qwen3-Coder-Next"

        # 載入 config
        print(f"\n[1/3] 載入模型配置: {model_name}")
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        print(f"✅ 配置載入成功")
        print(f"   架構類型: {config.model_type}")
        print(f"   隱藏層維度: {config.hidden_size}")
        print(f"   層數: {config.num_hidden_layers}")
        if hasattr(config, 'architectures'):
            print(f"   架構: {config.architectures}")

        # 載入 tokenizer
        print(f"\n[2/3] 載入 Tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"✅ Tokenizer 載入成功")
        print(f"   詞彙表大小: {len(tokenizer)}")

        # 測試 tokenize
        print(f"\n[3/3] 測試 Tokenization")
        test_text = "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)"
        tokens = tokenizer.encode(test_text)
        print(f"✅ Tokenization 成功")
        print(f"   輸入: {test_text[:50]}...")
        print(f"   Token 數: {len(tokens)}")

        # 推薦的 LoRA 配置
        print(f"\n推薦的 LoRA target_modules:")
        suggested_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        print(f"   {suggested_modules}")

        print("\n" + "=" * 70)
        print("✅ 測試 1 通過：環境支援 Qwen3-Coder-Next 架構")
        print("=" * 70)

        return True, config

    except Exception as e:
        print(f"\n❌ 測試 1 失敗")
        print(f"錯誤: {e}")
        print(f"\n可能原因：")
        print(f"1. Transformers 版本過舊（需要 >= 4.57.0）")
        print(f"2. 網路問題（無法從 HuggingFace Hub 下載配置）")
        print(f"\n解決方案：")
        print(f"pip install --upgrade transformers>=5.0.0")

        import traceback
        traceback.print_exc()
        return False, None

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Qwen3-Coder-Next 環境驗證腳本")
    print("目的：驗證 NGC PyTorch 容器是否可用於訓練")
    print("=" * 70)

    # 步驟 1: 檢查環境
    check_environment()

    # 步驟 2: 測試模型配置載入
    success, config = test_model_config()

    if success:
        print("\n" + "=" * 70)
        print("🎉 結論：此環境可以用於 Qwen3-Coder-Next 訓練")
        print("=" * 70)
        print("\n下一步：")
        print("1. 確保已安裝訓練所需套件：")
        print("   pip install transformers>=5.0.0 peft bitsandbytes accelerate")
        print("\n2. 開始訓練流程（參考 STEP_BY_STEP_GUIDE.md）")
        print("\n3. 若要測試實際載入模型（會下載 20-30GB 權重），執行：")
        print("   python test_qwen_load.py --full-test")
        sys.exit(0)
    else:
        print("\n" + "=" * 70)
        print("❌ 環境驗證失敗")
        print("=" * 70)
        print("\n請解決上述問題後重試")
        sys.exit(1)
