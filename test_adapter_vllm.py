#!/usr/bin/env python3
"""
測試 vLLM 是否正確載入 LoRA adapter

使用方式：
1. 確保 vLLM 服務已啟動並載入 adapter
2. 執行此腳本比較基礎模型 vs adapter 模型的輸出差異

python test_adapter_vllm.py --base-url http://localhost:8000/v1
"""

import argparse
import openai
from typing import List, Dict

def test_reasoning_task(client: openai.OpenAI, model: str, task: str) -> str:
    """測試推理任務"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一個專業的程式設計助手。請提供詳細的推理過程。"},
            {"role": "user", "content": task}
        ],
        max_tokens=500,
        temperature=0.1  # 低溫度確保可重複性
    )
    return response.choices[0].message.content

def compare_models(base_url: str, base_model: str, adapter_model: str):
    """比較基礎模型和 adapter 模型的推理能力"""

    client = openai.OpenAI(
        base_url=base_url,
        api_key="dummy"  # vLLM 本地部署通常不需要真實 key
    )

    # 測試案例（來自 SGR 論文的推理類型）
    test_cases = [
        {
            "name": "程式碼推理",
            "task": "解釋這段程式碼的時間複雜度：\n```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        if target - num in seen:\n            return [seen[target - num], i]\n        seen[num] = i\n```"
        },
        {
            "name": "演算法設計",
            "task": "設計一個演算法來找出陣列中第 k 大的元素，並說明你的推理過程。"
        },
        {
            "name": "除錯推理",
            "task": "這段程式碼有什麼問題？\n```python\ndef fibonacci(n):\n    if n == 0:\n        return 0\n    if n == 1:\n        return 1\n    return fibonacci(n-1) + fibonacci(n-1)\n```"
        }
    ]

    print("=" * 80)
    print("vLLM LoRA Adapter 測試")
    print("=" * 80)
    print(f"\n基礎模型: {base_model}")
    print(f"Adapter 模型: {adapter_model}")
    print(f"服務位址: {base_url}\n")

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"測試案例 {i}: {test_case['name']}")
        print(f"{'='*80}")
        print(f"\n問題：{test_case['task'][:100]}...\n")

        # 基礎模型回答
        print(f"[基礎模型回答]")
        try:
            base_answer = test_reasoning_task(client, base_model, test_case['task'])
            print(base_answer[:300] + "..." if len(base_answer) > 300 else base_answer)
        except Exception as e:
            print(f"❌ 錯誤: {e}")
            base_answer = None

        print(f"\n{'-'*80}\n")

        # Adapter 模型回答
        print(f"[SGR Adapter 模型回答]")
        try:
            adapter_answer = test_reasoning_task(client, adapter_model, test_case['task'])
            print(adapter_answer[:300] + "..." if len(adapter_answer) > 300 else adapter_answer)
        except Exception as e:
            print(f"❌ 錯誤: {e}")
            adapter_answer = None

        # 簡單比較
        if base_answer and adapter_answer:
            print(f"\n{'-'*80}")
            print(f"差異分析：")
            print(f"  基礎模型字數: {len(base_answer)}")
            print(f"  Adapter 模型字數: {len(adapter_answer)}")

            # 檢查是否包含推理關鍵詞
            reasoning_keywords = ['首先', '其次', '然後', '因此', '所以', '步驟', '推理']
            base_reasoning = sum(1 for kw in reasoning_keywords if kw in base_answer)
            adapter_reasoning = sum(1 for kw in reasoning_keywords if kw in adapter_answer)

            print(f"  基礎模型推理詞頻: {base_reasoning}")
            print(f"  Adapter 模型推理詞頻: {adapter_reasoning}")

            if adapter_reasoning > base_reasoning:
                print(f"  ✅ Adapter 模型展現更多結構化推理")
            elif adapter_reasoning == base_reasoning:
                print(f"  ⚠️  推理結構相似，可能需要更多訓練")
            else:
                print(f"  ⚠️  Adapter 模型推理詞彙較少（可能是回答更簡潔）")

        print()

    print("\n" + "=" * 80)
    print("測試完成")
    print("=" * 80)
    print("\n建議：")
    print("1. 比較兩個模型的推理深度和結構化程度")
    print("2. 檢查 adapter 模型是否展現 SGR 訓練的圖推理特性")
    print("3. 若差異不明顯，考慮增加訓練 epoch 或調整 LoRA rank")

def check_vllm_models(base_url: str):
    """檢查 vLLM 服務中可用的模型"""
    client = openai.OpenAI(base_url=base_url, api_key="dummy")

    try:
        models = client.models.list()
        print("\n可用模型：")
        for model in models.data:
            print(f"  - {model.id}")
        return [model.id for model in models.data]
    except Exception as e:
        print(f"❌ 無法連接到 vLLM 服務: {e}")
        return []

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="測試 vLLM LoRA adapter 載入效果")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="vLLM OpenAI API 端點（預設: http://localhost:8000/v1）"
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3-Coder-Next",
        help="基礎模型名稱"
    )
    parser.add_argument(
        "--adapter-model",
        default="sgr-adapter",
        help="Adapter 模型名稱（在 --lora-modules 中指定的名稱）"
    )

    args = parser.parse_args()

    # 先檢查可用模型
    available_models = check_vllm_models(args.base_url)

    if not available_models:
        print("\n請先啟動 vLLM 服務：")
        print(f"""
docker run --gpus all \\
  -v /home/jeff/models:/models \\
  -p 8000:8000 \\
  eugr/spark-vllm-docker:latest \\
  python -m vllm.entrypoints.openai.api_server \\
    --model Qwen/Qwen3-Coder-Next \\
    --enable-lora \\
    --lora-modules sgr-adapter=/models/qwen3-sgr-adapter \\
    --max-lora-rank 64
        """)
    else:
        # 執行比較測試
        compare_models(args.base_url, args.base_model, args.adapter_model)
