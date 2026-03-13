# SGR LoRA → GGUF 推理指南

> 將 SGR 訓練的 LoRA adapter 轉為 GGUF 格式，透過 llama.cpp 原生 LoRA 載入進行推理。

## 前置條件

| 項目 | 路徑 (spark1) |
|------|--------------|
| Base model (HF) | `~/models/Qwen3.5-27B/` |
| Base model (GGUF) | `~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf` |
| LoRA adapter (best) | `~/Documents/SGR-Self-Graph-Reasoning/outputs/qwen3.5-27b-sgr-qlora-fla/SGR-Qwen3.5-27B-Unsloth_42_qwen3_5_27b/best_model/` |
| llama.cpp | `~/llama.cpp/` (build 8157) |
| convert script | `~/llama.cpp/convert_lora_to_gguf.py` |
| llama-cli | `~/llama.cpp/build/bin/llama-cli` |
| llama-quantize | `~/llama.cpp/build/bin/llama-quantize` |

### LoRA 訓練摘要

- 模型: Qwen3.5-27B (NF4 QLoRA + flash-linear-attention)
- 任務: LogiQA 邏輯推理
- Best epoch: 2 (val_loss 0.2933, val_accuracy 75%)
- LoRA: r=16, alpha=32, targets=q/k/v/o/gate/up/down_proj
- Adapter 大小: 305 MB

---

## 步驟 1：安裝 convert 所需 Python 套件

```bash
pip3 install --user transformers safetensors gguf peft
```

驗證：

```bash
python3 ~/llama.cpp/convert_lora_to_gguf.py --help
```

---

## 步驟 2：轉換 LoRA adapter 為 GGUF

```bash
ADAPTER_DIR=~/Documents/SGR-Self-Graph-Reasoning/outputs/qwen3.5-27b-sgr-qlora-fla/SGR-Qwen3.5-27B-Unsloth_42_qwen3_5_27b/best_model
BASE_MODEL=~/models/Qwen3.5-27B
OUTPUT=~/models/Qwen3.5-27B-SGR-lora.gguf

python3 ~/llama.cpp/convert_lora_to_gguf.py \
    "$ADAPTER_DIR" \
    --base "$BASE_MODEL" \
    --outfile "$OUTPUT"
```

預期輸出：
- 產生 `~/models/Qwen3.5-27B-SGR-lora.gguf`（約 300-600 MB）

### 常見問題

- **`base_model_name_or_path` 指向容器路徑 `/workspace/models/Qwen3.5-27B`**：
  `convert_lora_to_gguf.py` 會讀取 `adapter_config.json` 的 `base_model_name_or_path`，
  如果路徑找不到，用 `--base` 參數覆蓋即可。

---

## 步驟 3：量化 base model 為 Q4_K_M（可選）

目前 base GGUF 只有 Q8_0（3.6 GB per shard），如需更小的 Q4_K_M：

```bash
~/llama.cpp/build/bin/llama-quantize \
    ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf \
    ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
    Q4_K_M
```

或從 HF 格式直接轉：

```bash
python3 ~/llama.cpp/convert_hf_to_gguf.py ~/models/Qwen3.5-27B \
    --outfile ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
    --outtype q4_k_m
```

---

## 步驟 4：推理測試

### 4a. 基本載入測試

```bash
BASE_GGUF=~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf
LORA_GGUF=~/models/Qwen3.5-27B-SGR-lora.gguf

# 確認模型能正常載入
~/llama.cpp/build/bin/llama-cli \
    -m "$BASE_GGUF" \
    --lora "$LORA_GGUF" \
    -p "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n" \
    -n 32 --no-warmup
```

### 4b. LogiQA 格式測試（驗證訓練效果）

```bash
~/llama.cpp/build/bin/llama-cli \
    -m "$BASE_GGUF" \
    --lora "$LORA_GGUF" \
    -n 512 \
    -p "<|im_start|>user
Based on the following context and question, select the correct answer.

Context: All managers in the company have at least a master's degree. Some employees with a master's degree are not managers. All managers participate in the annual strategy meeting.

Question: Which of the following can be logically concluded?
A. All employees with a master's degree participate in the annual strategy meeting.
B. Some employees who participate in the annual strategy meeting are not managers.
C. Some employees with a master's degree do not participate in the annual strategy meeting.
D. All participants of the annual strategy meeting have a master's degree.

Answer:<|im_end|>
<|im_start|>assistant
"
```

預期：模型應選 C（部分碩士員工不是管理者，因此不一定參加策略會議）。

### 4c. 自由問答測試（對比有無 LoRA）

先不載入 LoRA（baseline）：

```bash
~/llama.cpp/build/bin/llama-cli \
    -m "$BASE_GGUF" \
    -n 512 \
    -p "<|im_start|>user
If it rains, the ground gets wet. The ground is not wet. What can we conclude? Explain your reasoning step by step.
<|im_end|>
<|im_start|>assistant
"
```

再載入 LoRA（SGR fine-tuned）：

```bash
~/llama.cpp/build/bin/llama-cli \
    -m "$BASE_GGUF" \
    --lora "$LORA_GGUF" \
    -n 512 \
    -p "<|im_start|>user
If it rains, the ground gets wet. The ground is not wet. What can we conclude? Explain your reasoning step by step.
<|im_end|>
<|im_start|>assistant
"
```

比較兩者的推理結構、步驟清晰度、邏輯正確性。

### 4d. 中文邏輯推理測試

```bash
~/llama.cpp/build/bin/llama-cli \
    -m "$BASE_GGUF" \
    --lora "$LORA_GGUF" \
    -n 512 \
    -p "<|im_start|>user
根據以下資訊回答問題：

前提：
1. 所有程式設計師都會邏輯思考
2. 有些邏輯思考能力強的人不是程式設計師
3. 小明是程式設計師

問題：以下哪個結論一定成立？
A. 小明邏輯思考能力強
B. 所有邏輯思考能力強的人都是程式設計師
C. 有些程式設計師邏輯思考能力不強
D. 小明不一定會邏輯思考

回答：<|im_end|>
<|im_start|>assistant
"
```

預期：模型應選 A。

---

## 驗證清單

- [ ] `convert_lora_to_gguf.py` 成功產出 LoRA GGUF 檔案
- [ ] `llama-cli` 能正常載入 base + LoRA（無 error）
- [ ] LogiQA 格式測試（4b）回答正確
- [ ] 自由問答（4c）有/無 LoRA 對比顯示推理品質差異
- [ ] 中文推理（4d）回答正確

---

## 附註

### 為什麼用原生 LoRA 載入而非 merge？

- **省磁碟空間**：LoRA GGUF ~300-600 MB vs merged model ~15-54 GB
- **靈活性**：可以快速切換不同 LoRA adapter
- **推理速度**：llama.cpp LoRA 載入有輕微 overhead，但對於測試足夠

### 如果需要 merge（未來生產環境）

參考 `merge_and_export.md`（待建立），使用 Unsloth 的 `merge_and_unload()` + `convert_hf_to_gguf.py`。

### LoRA 對 Qwen3.5 hybrid attention 的影響

Qwen3.5-27B 每 4 層有 3 層 DeltaNet（線性注意力）+ 1 層標準注意力。
LoRA 同時作用在兩種 attention 的 q/k/v/o_proj，因此推理時需要確認
llama.cpp 版本支援 Qwen3.5 架構（build 8157+ 應該支援）。
