# LoRA Adapter 部署到 vLLM 完整指南

## 概述

訓練完成後，你會得到一個輕量級的 LoRA adapter（約 100-500MB），可以動態載入到 vLLM 推理服務中，無需修改基礎模型。

---

## 訓練產出結構

訓練完成後的 adapter 目錄：

```
/home/jeff/models/qwen3-sgr-adapter/
├── adapter_config.json         # LoRA 配置（rank, alpha, target_modules）
├── adapter_model.safetensors   # LoRA 權重矩陣（A 和 B 矩陣）
└── (可選) training_args.bin    # 訓練參數記錄
```

**重要特性：**
- ✅ 基礎模型（Qwen/Qwen3-Coder-Next）保持不變
- ✅ Adapter 檔案小（通常 < 1GB）
- ✅ 可以同時載入多個 adapter 並動態切換
- ✅ 支援 A/B 測試不同訓練版本

---

## 部署方式

### 方式 1：單一 Adapter 部署（推薦新手）

最簡單的方式，啟動時載入一個 adapter。

#### 步驟 1：確認 adapter 位置

```bash
# 在 DGX Spark 上
ls -lh /home/jeff/models/qwen3-sgr-adapter/
# 應該看到：
# adapter_config.json
# adapter_model.safetensors
```

#### 步驟 2：啟動 vLLM 並載入 adapter

```bash
# 使用你之前成功部署的 Docker 映像
docker run -d --name vllm-sgr \
  --gpus all \
  -v /home/jeff/models:/models \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules sgr=/models/qwen3-sgr-adapter \
    --max-lora-rank 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 32768
```

**參數說明：**
- `--enable-lora`：啟用 LoRA 支援
- `--lora-modules sgr=/path`：
  - `sgr` 是 adapter 的**別名**（API 呼叫時使用）
  - `/models/qwen3-sgr-adapter` 是實際路徑
- `--max-lora-rank 64`：必須 >= 訓練時的 `lora_r` 參數（預設 64）

#### 步驟 3：測試 API

```bash
# 測試基礎模型（未使用 adapter）
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Coder-Next",
    "messages": [
      {"role": "user", "content": "解釋快速排序"}
    ]
  }'

# 測試 SGR adapter 模型
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sgr",
    "messages": [
      {"role": "user", "content": "解釋快速排序"}
    ]
  }'
```

---

### 方式 2：多 Adapter 部署（進階）

同時載入多個 adapter，適合 A/B 測試或多任務場景。

#### 範例：同時部署三個版本

```bash
docker run -d --name vllm-multi-adapter \
  --gpus all \
  -v /home/jeff/models:/models \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules \
      sgr-v1=/models/qwen3-sgr-adapter-v1 \
      sgr-v2=/models/qwen3-sgr-adapter-v2 \
      coding-expert=/models/qwen3-coding-adapter \
    --max-lora-rank 64
```

**API 使用：**

```python
import openai

client = openai.OpenAI(
    base_url="http://dgx-spark-ip:8000/v1",
    api_key="dummy"
)

# 使用 v1 版本
response_v1 = client.chat.completions.create(
    model="sgr-v1",
    messages=[{"role": "user", "content": "實作二元搜尋"}]
)

# 使用 v2 版本
response_v2 = client.chat.completions.create(
    model="sgr-v2",
    messages=[{"role": "user", "content": "實作二元搜尋"}]
)

# 比較輸出
print("V1:", response_v1.choices[0].message.content)
print("V2:", response_v2.choices[0].message.content)
```

---

## 驗證 Adapter 是否生效

### 方法 1：使用提供的測試腳本

```bash
# 在本機或遠端機器上
python test_adapter_vllm.py \
  --base-url http://dgx-spark-ip:8000/v1 \
  --base-model Qwen/Qwen3-Coder-Next \
  --adapter-model sgr
```

**腳本會自動：**
1. 測試基礎模型和 adapter 模型的推理差異
2. 比較推理結構化程度
3. 分析 SGR 訓練效果

### 方法 2：手動比較輸出

**測試案例：程式碼推理**

```python
test_prompt = """
解釋這段程式碼的時間複雜度，並說明你的推理過程：

def two_sum(nums, target):
    seen = {}
    for i, num in enumerate(nums):
        if target - num in seen:
            return [seen[target - num], i]
        seen[num] = i
"""

# 分別呼叫基礎模型和 adapter 模型
# 觀察 adapter 模型是否：
# 1. 提供更結構化的推理步驟
# 2. 展現圖推理（節點、邊、依賴關係）
# 3. 包含驗證和反思過程
```

**預期差異（SGR 訓練後）：**

| 特性 | 基礎模型 | SGR Adapter 模型 |
|------|----------|------------------|
| 推理步驟 | 簡短描述 | 明確步驟分解 |
| 圖結構 | 無 | 包含節點、依賴關係 |
| 驗證 | 少 | 包含驗證步驟 |
| 反思 | 無 | 可能包含自我修正 |

---

## 效能考量

### 記憶體使用

```
基礎模型（FP8）:        ~40GB
單個 LoRA adapter:      ~0.5GB
多個 adapter (x3):      ~1.5GB
總計:                   ~42GB（單 DGX Spark 128GB 記憶體可輕鬆支援）
```

### 推理速度

- LoRA adapter 對推理速度影響極小（< 5% overhead）
- vLLM 會將 adapter 權重預載入到 GPU 記憶體
- 多 adapter 切換時無需重新載入基礎模型

### 最佳化建議

```bash
# 生產環境推薦配置
docker run -d --name vllm-prod \
  --gpus all \
  --shm-size 16g \
  -v /home/jeff/models:/models \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules sgr=/models/qwen3-sgr-adapter \
    --max-lora-rank 64 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 32768 \
    --tensor-parallel-size 1 \
    --enable-prefix-caching \
    --trust-remote-code
```

---

## 常見問題

### Q1: 如何知道 adapter 是否真的被使用？

**A1: 檢查 vLLM 啟動日誌**

```bash
docker logs vllm-sgr | grep -i lora
# 應該看到：
# INFO: Loaded LoRA adapter 'sgr' from /models/qwen3-sgr-adapter
# INFO: LoRA rank: 64, alpha: 128
```

### Q2: 基礎模型和 adapter 模型輸出差異不大？

**A2: 可能原因：**

1. **訓練不足**：增加訓練 epoch 或調整學習率
2. **LoRA rank 太小**：嘗試 `r=128` 而非 `r=64`
3. **測試案例不適合**：SGR 專注於推理任務，簡單問答可能差異小

**解決方案：**
```bash
# 測試更複雜的推理任務
curl http://localhost:8000/v1/chat/completions \
  -d '{
    "model": "sgr",
    "messages": [{
      "role": "user",
      "content": "設計一個演算法找出兩個排序陣列的中位數，時間複雜度要求 O(log(m+n))，並詳細說明推理過程"
    }]
  }'
```

### Q3: 如何更新 adapter 而不重啟 vLLM？

**A3: vLLM 目前不支援熱更新 adapter，需要重啟服務**

```bash
# 停止舊服務
docker stop vllm-sgr && docker rm vllm-sgr

# 更新 adapter 檔案
cp -r /path/to/new/adapter /home/jeff/models/qwen3-sgr-adapter-v2

# 啟動新服務
docker run -d --name vllm-sgr ...
```

### Q4: 可以同時使用多個 adapter 嗎？

**A4: 可以載入多個，但每次推理只能用一個**

```python
# ✅ 正確：單次呼叫使用一個 adapter
response = client.chat.completions.create(
    model="sgr-v1",  # 使用 v1
    messages=[...]
)

# ❌ 不支援：無法同時啟用多個 adapter
# （vLLM 不支援 adapter 疊加）
```

### Q5: adapter 檔案可以跨機器使用嗎？

**A5: 可以，但需要確保基礎模型版本一致**

```bash
# 機器 A 訓練
# 產生 /models/qwen3-sgr-adapter

# 複製到機器 B
scp -r /models/qwen3-sgr-adapter user@machine-b:/models/

# 機器 B 部署（確保使用相同的 Qwen3-Coder-Next 版本）
docker run ... --lora-modules sgr=/models/qwen3-sgr-adapter
```

---

## 完整部署工作流程

### 1. 訓練階段（PyTorch + PEFT）

```bash
# 在 DGX Spark 上
python train_qwen3_sgr.py \
  --output_dir /home/jeff/models/qwen3-sgr-adapter \
  --num_train_epochs 3 \
  --lora_r 64
```

### 2. 驗證 Adapter 產出

```bash
ls -lh /home/jeff/models/qwen3-sgr-adapter/
# 確認有：
# - adapter_config.json
# - adapter_model.safetensors
```

### 3. 部署到 vLLM

```bash
docker run -d --name vllm-sgr \
  --gpus all \
  -v /home/jeff/models:/models \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules sgr=/models/qwen3-sgr-adapter \
    --max-lora-rank 64
```

### 4. 測試驗證

```bash
# 檢查服務狀態
curl http://localhost:8000/health

# 列出可用模型
curl http://localhost:8000/v1/models

# 執行推理測試
python test_adapter_vllm.py
```

### 5. 效能評估

```bash
# 使用評估腳本（來自 EVALUATION_PLAN.md）
python evaluate_sgr.py \
  --base-model Qwen/Qwen3-Coder-Next \
  --adapter-model sgr \
  --test-data data/test_split.jsonl
```

---

## 進階：Adapter 版本管理

建議使用 Git LFS 或 DVC 管理 adapter 版本：

```bash
# 使用 Git LFS
git lfs track "*.safetensors"
git add .gitattributes
git add qwen3-sgr-adapter/
git commit -m "Add SGR adapter v1.0 - trained on 8,387 samples"
git tag sgr-v1.0

# 或使用目錄命名
/home/jeff/models/
├── qwen3-sgr-adapter-v1.0-epoch3/
├── qwen3-sgr-adapter-v1.1-epoch5/
└── qwen3-sgr-adapter-v2.0-newdata/
```

---

## 參考資源

- **vLLM LoRA 文檔**: https://docs.vllm.ai/en/latest/models/lora.html
- **PEFT 文檔**: https://huggingface.co/docs/peft
- **測試腳本**: `test_adapter_vllm.py`
- **訓練指南**: `STEP_BY_STEP_GUIDE.md`
- **評估計畫**: `EVALUATION_PLAN.md`

---

**總結：**

訓練 → Adapter 檔案 → vLLM `--lora-modules` → OpenAI API 呼叫

整個流程無需修改基礎模型，adapter 可以輕鬆版本管理和 A/B 測試。
