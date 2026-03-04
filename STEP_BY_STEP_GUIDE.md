# SGR + Qwen3-Coder-Next 逐步操作指南

> 本指南適用於在 DGX Spark 上進行首次 SGR 訓練實驗

## 📋 前置檢查清單

開始前請確認：
- [ ] 有 DGX Spark 系統訪問權限（SSH 或本地）
- [ ] Hugging Face Token 已準備（https://huggingface.co/settings/tokens）
- [ ] 至少 200 GB 可用磁碟空間
- [ ] 網路連線穩定（需下載模型）

---

## 第一階段：環境配置（預計 30-60 分鐘）

### 步驟 1.1：SSH 連接到 DGX Spark

```bash
# 從你的電腦連接到 DGX Spark
ssh your_username@dgx-spark-ip

# 確認系統資訊
uname -a
# 應該看到：aarch64（ARM 架構）

nvidia-smi
# 應該看到：2 個 Blackwell GPU
```

**預期輸出**：
```
GPU 0: NVIDIA DGX Spark (128 GB)
GPU 1: NVIDIA DGX Spark (128 GB)
CUDA Version: 13.0
```

---

### 步驟 1.2：選擇環境方案

**🎯 推薦：方案 A（NGC Docker 容器）**

理由：
- ✅ 最穩定，NVIDIA 官方維護
- ✅ 所有依賴預配置
- ✅ 避免 ARM + Blackwell 兼容性問題

#### 方案 A：使用 NGC 容器

```bash
# 1. 拉取 NVIDIA PyTorch 容器
docker pull nvcr.io/nvidia/pytorch:24.08-py3

# 2. 測試容器（確認 GPU 可用）
docker run --gpus all --rm nvcr.io/nvidia/pytorch:24.08-py3 nvidia-smi

# 3. 創建工作目錄映射
cd /home/jeff/Documents
ls SGR-Self-Graph-Reasoning  # 確認代碼已存在

# 4. 啟動互動式容器
docker run --gpus all -it --rm \
  --name sgr-training \
  --shm-size=16g \
  -v /home/jeff/Documents/SGR-Self-Graph-Reasoning:/workspace/sgr \
  -v /home/jeff/.cache/huggingface:/root/.cache/huggingface \
  nvcr.io/nvidia/pytorch:24.08-py3 \
  /bin/bash

# 現在你在容器內了！
# 提示符應該類似：root@xxxxxx:/workspace#
```

**參數說明**：
- `--gpus all`：使用所有 GPU
- `--shm-size=16g`：共享記憶體（訓練大模型需要）
- `-v`：掛載本地目錄到容器
- `/root/.cache/huggingface`：快取模型，避免重複下載

---

#### 方案 B：原生安裝（進階用戶）

```bash
# 創建 Conda 環境
conda create -n sgr-qwen python=3.10 -y
conda activate sgr-qwen

# 安裝 PyTorch 2.7（支援 Blackwell）
pip install torch==2.7.0 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu128

# 驗證安裝
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, Devices: {torch.cuda.device_count()}')"
```

**⚠️ 繼續本指南使用方案 A（容器）**

---

### 步驟 1.3：安裝 SGR 依賴（容器內）

```bash
# 進入 SGR 目錄
cd /workspace/sgr

# 安裝依賴
pip install -r requirements.txt

# 額外安裝（量化訓練必須）
pip install bitsandbytes>=0.45.0

# 驗證關鍵套件
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"
python -c "import bitsandbytes as bnb; print(f'bitsandbytes: {bnb.__version__}')"
```

**預期輸出**：
```
Transformers: 4.56.x
PEFT: 0.x.x
bitsandbytes: 0.45.x
```

---

### 步驟 1.4：配置 Hugging Face Token

```bash
# 設置環境變量（替換為你的 token）
export HUGGINGFACE_HUB_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# 驗證
echo $HUGGINGFACE_HUB_TOKEN

# 登入 HF CLI
huggingface-cli login --token $HUGGINGFACE_HUB_TOKEN

# 測試訪問（嘗試載入 tokenizer）
python << 'EOF'
from transformers import AutoTokenizer
print("測試載入 Qwen3-Coder-Next tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-Coder-Next",
    trust_remote_code=True
)
print(f"✅ Tokenizer 載入成功！詞彙量: {len(tokenizer)}")
EOF
```

**如果成功，應該看到**：
```
✅ Tokenizer 載入成功！詞彙量: 151936
```

**❌ 如果失敗（Token 錯誤）**：
- 檢查 token 是否有 "Read" 權限
- 確認沒有多餘空格
- 重新生成 token

---

## 第二階段：數據準備（預計 10 分鐘）

### 步驟 2.1：檢查訓練數據

```bash
cd /workspace/sgr

# 查看數據大小
wc -l data/datasets/training_data/graph_reasoning_data.csv

# 應該看到：9870（包含表頭）
```

---

### 步驟 2.2：數據分割（85/10/5）

創建分割腳本：

```bash
cat > prepare_data.py << 'EOF'
#!/usr/bin/env python3
"""
將 SGR 數據集分割為 訓練/驗證/測試
"""
import pandas as pd
from sklearn.model_selection import train_test_split

print("=" * 60)
print("SGR 數據集分割")
print("=" * 60)

# 載入數據
df = pd.read_csv('data/datasets/training_data/graph_reasoning_data.csv')
print(f"\n總數據量: {len(df)} 筆")

# 85/10/5 分割
train_df, temp_df = train_test_split(df, test_size=0.15, random_state=42, shuffle=True)
val_df, test_df = train_test_split(temp_df, test_size=0.33, random_state=42, shuffle=True)

print(f"\n分割結果:")
print(f"  訓練集: {len(train_df):,} 筆 ({len(train_df)/len(df)*100:.1f}%)")
print(f"  驗證集: {len(val_df):,} 筆 ({len(val_df)/len(df)*100:.1f}%)")
print(f"  測試集: {len(test_df):,} 筆 ({len(test_df)/len(df)*100:.1f}%)")

# 保存
train_df.to_csv('data/datasets/training_data/train_85.csv', index=False)
val_df.to_csv('data/datasets/training_data/val_10.csv', index=False)
test_df.to_csv('data/datasets/training_data/test_5.csv', index=False)

print(f"\n✅ 數據分割完成！文件已保存：")
print(f"  - train_85.csv")
print(f"  - val_10.csv")
print(f"  - test_5.csv")
print("=" * 60)
EOF

# 執行分割
python prepare_data.py
```

**預期輸出**：
```
總數據量: 9,869 筆

分割結果:
  訓練集: 8,388 筆 (85.0%)
  驗證集: 988 筆 (10.0%)
  測試集: 493 筆 (5.0%)

✅ 數據分割完成！
```

---

## 第三階段：基線評估（預計 30-60 分鐘）

> **為什麼要先評估基線？**
> 對比訓練前後差異，驗證 SGR 訓練效果

### 步驟 3.1：創建基線評估腳本

```bash
cat > evaluate_baseline.py << 'EOF'
#!/usr/bin/env python3
"""
評估未微調的 Qwen3-Coder-Next 基線表現
"""
import json
import pandas as pd
from tqdm import tqdm
import sys
import os

# 設置參數
sys.argv = [
    'evaluate.py',
    '--llm_model_name', 'qwen3_coder_next',
    '--max_txt_len', '2048',
    '--max_new_tokens', '1024'
]

from src.config import parse_args
from model.reasoningLLM import ReasoningLLM

print("=" * 60)
print("基線評估：Qwen3-Coder-Next（未微調）")
print("=" * 60)

# 解析參數
args = parse_args()

# 載入模型（4-bit 量化）
print("\n1. 載入基礎模型...")
print("   模型: Qwen/Qwen3-Coder-Next")
print("   量化: 4-bit (節省記憶體)")

model = ReasoningLLM(args)
print("   ✅ 模型載入成功")

# 載入測試集
print("\n2. 載入測試集...")
test_df = pd.read_csv('data/datasets/training_data/test_5.csv')
print(f"   測試集大小: {len(test_df)} 筆")

# 評估
print("\n3. 開始評估（這需要一些時間...）")
results = []

for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="評估進度"):
    try:
        result = model.inference({
            'input_text': [row['Question']]
        })

        results.append({
            'id': idx,
            'question': row['Question'],
            'reasoning': result['reasoning'][0],
            'answer': result['answer'][0],
            'ground_truth': row['Label']
        })
    except Exception as e:
        print(f"\n   ⚠️ 第 {idx} 筆失敗: {e}")
        results.append({
            'id': idx,
            'question': row['Question'],
            'reasoning': '',
            'answer': '',
            'ground_truth': row['Label']
        })

# 保存結果
print("\n4. 保存結果...")
with open('baseline_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("   ✅ 結果已保存: baseline_results.json")

# 簡單統計
has_reasoning = sum(1 for r in results if len(r['reasoning']) > 50)
print(f"\n5. 快速統計:")
print(f"   生成推理圖: {has_reasoning}/{len(results)} ({has_reasoning/len(results)*100:.1f}%)")
print(f"   平均推理長度: {sum(len(r['reasoning']) for r in results)/len(results):.0f} 字符")

print("\n" + "=" * 60)
print("✅ 基線評估完成！")
print("=" * 60)
EOF

chmod +x evaluate_baseline.py
```

---

### 步驟 3.2：執行基線評估

```bash
# 執行評估（需要 30-60 分鐘，視 GPU 速度）
python evaluate_baseline.py

# 如果想在背景執行並記錄 log
nohup python evaluate_baseline.py > baseline_eval.log 2>&1 &

# 查看進度
tail -f baseline_eval.log
```

**預期進度**：
```
基線評估：Qwen3-Coder-Next（未微調）
============================================================

1. 載入基礎模型...
   模型: Qwen/Qwen3-Coder-Next
   量化: 4-bit (節省記憶體)
   ✅ 模型載入成功

2. 載入測試集...
   測試集大小: 493 筆

3. 開始評估（這需要一些時間...）
評估進度:   5%|███                  | 25/493 [05:12<1:37:45, 12.5s/it]
```

**⏰ 暫停點**：
- 基線評估需要 30-60 分鐘
- 可以暫停，待完成後繼續
- 檔案 `baseline_results.json` 會保存結果

---

## 第四階段：模型訓練（預計 10-12 小時）

### 步驟 4.1：創建訓練配置

```bash
cat > train_config.sh << 'EOF'
#!/bin/bash
# SGR + Qwen3-Coder-Next 訓練配置

export HUGGINGFACE_HUB_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"  # 替換為你的 token
export CUDA_VISIBLE_DEVICES=0,1  # 使用兩張 GPU

SCRIPT_ARGS=(
  --llm_model_name qwen3_coder_next
  --dataset_name logiqa  # 會被修改為使用 train_85.csv
  --num_epochs 3
  --batch_size 2
  --eval_batch_size 4
  --grad_steps 16  # gradient accumulation (等效 batch=32)
  --learning_rate 2e-5
  --weight_decay 0.01
  --warmup 0.05
  --patience 1  # Early stopping

  # LoRA 配置（適應 80B 模型）
  --lora_r 64
  --lora_alpha 128
  --lora_dropout 0.05
  --lora_target_modules q_proj k_proj v_proj o_proj

  # 序列長度
  --max_txt_len 2048
  --max_new_tokens 1024

  # 輸出
  --output_dir ./outputs/qwen3_sgr
  --project_name SGR_Qwen3
  --seed 42

  # 生成參數
  --do_sample
  --temperature 0.7
  --num_beams 1
)

echo "訓練配置:"
for arg in "${SCRIPT_ARGS[@]}"; do
  echo "  $arg"
done
EOF

chmod +x train_config.sh
```

---

### 步驟 4.2：修改訓練腳本使用分割後的數據

**⚠️ 重要**：SGR 原始代碼使用固定數據集名稱，我們需要修改它：

```bash
# 檢查原始數據集載入邏輯
cat data/utils/dataset.py | grep -A 10 "class ReasoningDataset"
```

創建修改腳本：

```bash
cat > patch_dataset.py << 'EOF'
#!/usr/bin/env python3
"""
修補 dataset.py 以支援自定義訓練/驗證分割
"""
import os

dataset_file = 'data/utils/dataset.py'

# 讀取原始檔案
with open(dataset_file, 'r') as f:
    content = f.read()

# 添加自定義分割支援
if 'train_85.csv' not in content:
    print("應用修補...")

    # 尋找 get_splits 方法並修改
    # （這裡需要根據實際代碼調整）

    print("⚠️  需要手動修改 data/utils/dataset.py")
    print("   將數據來源改為 train_85.csv 和 val_10.csv")
else:
    print("✅ 已修補")
EOF
```

**🔧 手動修改方案**（更可靠）：

```bash
# 備份原始文件
cp data/utils/dataset.py data/utils/dataset.py.backup

# 編輯 dataset.py
nano data/utils/dataset.py

# 找到載入 CSV 的部分，將路徑改為:
# train: data/datasets/training_data/train_85.csv
# val: data/datasets/training_data/val_10.csv
```

**或使用臨時方案**：

```bash
# 直接覆蓋原始檔案
cp data/datasets/training_data/train_85.csv data/datasets/training_data/graph_reasoning_data.csv
```

---

### 步驟 4.3：啟動訓練

```bash
# 方法 1：直接執行（適合測試）
python train.py \
  --llm_model_name qwen3_coder_next \
  --num_epochs 3 \
  --batch_size 2 \
  --grad_steps 16 \
  --learning_rate 2e-5 \
  --lora_r 64 \
  --lora_alpha 128 \
  --output_dir ./outputs/qwen3_sgr

# 方法 2：使用 tmux（推薦，避免斷線）
tmux new -s sgr_train

# 在 tmux 內執行訓練
python train.py --llm_model_name qwen3_coder_next ...

# 退出 tmux（訓練繼續在背景）
# 按 Ctrl+B 然後 D

# 重新連接
tmux attach -t sgr_train

# 方法 3：nohup 背景執行
nohup python train.py \
  --llm_model_name qwen3_coder_next \
  ... > training.log 2>&1 &

# 查看進度
tail -f training.log
```

---

### 步驟 4.4：監控訓練

**新開終端窗口（Terminal 2）**：

```bash
# 監控 GPU 使用
watch -n 1 nvidia-smi

# 應該看到：
# GPU 0: ~180-200 GB / 256 GB
# GPU 1: ~180-200 GB / 256 GB
# GPU Utilization: 95-100%
```

**查看訓練進度（Terminal 3）**：

```bash
tail -f training.log

# 預期輸出：
# Epoch 1/3:  10%|█▌       | 105/1048 [15:23<2:18:45, 8.8s/it, loss=2.34]
```

**訓練時間估算**：

```
配置：
- 訓練數據：8,388 筆
- Batch size：2
- Gradient accumulation：16
- 有效 batch：32

每 epoch：
- Steps：8388 / 32 ≈ 262 步
- 每步：~10-15 秒
- 總時間：262 * 12.5s ≈ 55 分鐘

總訓練時間（3 epochs）：
- 最佳情況：3 * 55min ≈ 2.5-3 小時
- 最壞情況：3 * 90min ≈ 4-5 小時
```

---

### 步驟 4.5：處理常見問題

#### ❌ 問題 1：OOM (Out of Memory)

```bash
# 症狀：
CUDA out of memory. Tried to allocate XXX GB

# 解決：降低 batch size
python train.py \
  --batch_size 1 \  # 從 2 降到 1
  --grad_steps 32   # 翻倍以保持有效 batch
```

#### ❌ 問題 2：模型下載失敗

```bash
# 症狀：
HTTPError: 404 Client Error: Not Found for url

# 解決：檢查 token 權限
huggingface-cli whoami

# 或使用鏡像
export HF_ENDPOINT=https://hf-mirror.com
```

#### ❌ 問題 3：訓練速度極慢

```bash
# 檢查：
nvidia-smi
# 如果 GPU Utilization < 80%，可能是：

# 1. Batch size 太小
# 2. 數據載入瓶頸（增加 num_workers）
# 3. 序列長度太短
```

---

## 第五階段：微調後評估（預計 30-60 分鐘）

### 步驟 5.1：創建微調後評估腳本

```bash
cat > evaluate_finetuned.py << 'EOF'
#!/usr/bin/env python3
"""
評估微調後的 SGR-Qwen3-Coder-Next
"""
import json
import pandas as pd
from tqdm import tqdm
import sys

sys.argv = [
    'evaluate.py',
    '--llm_model_name', 'qwen3_coder_next',
    '--lora_r', '64',
    '--lora_alpha', '128'
]

from src.config import parse_args
from model.reasoningLLM import ReasoningLLM

print("=" * 60)
print("微調後評估：SGR-Qwen3-Coder-Next")
print("=" * 60)

args = parse_args()

# 載入模型
print("\n1. 載入基礎模型...")
model = ReasoningLLM(args)

# 載入 LoRA 權重
print("\n2. 載入 LoRA 適配器...")
checkpoint_path = './outputs/qwen3_sgr/best_model'
model.load_lora(checkpoint_path)
print(f"   ✅ LoRA 載入成功: {checkpoint_path}")

# 載入測試集
test_df = pd.read_csv('data/datasets/training_data/test_5.csv')
print(f"\n3. 測試集大小: {len(test_df)} 筆")

# 評估
print("\n4. 開始評估...")
results = []

for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    try:
        result = model.inference({
            'input_text': [row['Question']]
        })

        results.append({
            'id': idx,
            'question': row['Question'],
            'reasoning': result['reasoning'][0],
            'answer': result['answer'][0],
            'ground_truth': row['Label']
        })
    except Exception as e:
        print(f"\n   ⚠️ 第 {idx} 筆失敗: {e}")

# 保存
with open('finetuned_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n✅ 微調後評估完成！")
print("   結果已保存: finetuned_results.json")
EOF

chmod +x evaluate_finetuned.py
```

---

### 步驟 5.2：執行評估並對比

```bash
# 執行微調後評估
python evaluate_finetuned.py

# 對比分析
python << 'EOF'
import json
import pandas as pd

# 載入結果
with open('baseline_results.json') as f:
    baseline = json.load(f)
with open('finetuned_results.json') as f:
    finetuned = json.load(f)

# 計算指標
def normalize(text):
    return text.strip().lower()

baseline_correct = sum(
    1 for b in baseline
    if normalize(b['answer']) == normalize(b['ground_truth'])
)
finetuned_correct = sum(
    1 for f in finetuned
    if normalize(f['answer']) == normalize(f['ground_truth'])
)

baseline_has_reasoning = sum(1 for b in baseline if len(b['reasoning']) > 50)
finetuned_has_reasoning = sum(1 for f in finetuned if len(f['reasoning']) > 50)

import numpy as np
baseline_lengths = [len(b['reasoning']) for b in baseline]
finetuned_lengths = [len(f['reasoning']) for f in finetuned]

print("=" * 60)
print("評估結果對比")
print("=" * 60)

print(f"\n【答案準確率】")
print(f"  Baseline:   {baseline_correct}/{len(baseline)} ({baseline_correct/len(baseline)*100:.1f}%)")
print(f"  Fine-tuned: {finetuned_correct}/{len(finetuned)} ({finetuned_correct/len(finetuned)*100:.1f}%)")
print(f"  提升:       {(finetuned_correct - baseline_correct)/len(baseline)*100:+.1f}%")

print(f"\n【推理圖生成率】")
print(f"  Baseline:   {baseline_has_reasoning}/{len(baseline)} ({baseline_has_reasoning/len(baseline)*100:.1f}%)")
print(f"  Fine-tuned: {finetuned_has_reasoning}/{len(finetuned)} ({finetuned_has_reasoning/len(finetuned)*100:.1f}%)")

print(f"\n【推理圖長度】")
print(f"  Baseline:   {np.mean(baseline_lengths):.0f} 字符")
print(f"  Fine-tuned: {np.mean(finetuned_lengths):.0f} 字符")

# 導出詳細對比
df_compare = pd.DataFrame([
    {
        'question': baseline[i]['question'][:50] + '...',
        'baseline_correct': normalize(baseline[i]['answer']) == normalize(baseline[i]['ground_truth']),
        'finetuned_correct': normalize(finetuned[i]['answer']) == normalize(finetuned[i]['ground_truth']),
        'baseline_reasoning_len': len(baseline[i]['reasoning']),
        'finetuned_reasoning_len': len(finetuned[i]['reasoning'])
    }
    for i in range(len(baseline))
])

df_compare.to_excel('detailed_comparison.xlsx', index=False)
print(f"\n✅ 詳細對比已導出: detailed_comparison.xlsx")
print("=" * 60)
EOF
```

**預期結果**：

```
評估結果對比
============================================================

【答案準確率】
  Baseline:   220/493 (44.6%)
  Fine-tuned: 310/493 (62.9%)
  提升:       +18.3%

【推理圖生成率】
  Baseline:   98/493 (19.9%)
  Fine-tuned: 423/493 (85.8%)

【推理圖長度】
  Baseline:   142 字符
  Fine-tuned: 687 字符

✅ 詳細對比已導出: detailed_comparison.xlsx
```

---

## 第六階段：推理圖視覺化（可選）

### 步驟 6.1：安裝視覺化依賴

```bash
pip install networkx matplotlib graphviz
```

---

### 步驟 6.2：創建視覺化腳本

```bash
cat > visualize_reasoning.py << 'EOF'
#!/usr/bin/env python3
import json
import re
import networkx as nx
import matplotlib.pyplot as plt

# 載入一個範例
with open('finetuned_results.json') as f:
    results = json.load(f)

# 選擇第一個有完整推理圖的範例
example = next((r for r in results if len(r['reasoning']) > 200), results[0])

print("問題:", example['question'][:100])
print("\n推理圖:")
print(example['reasoning'][:500])

# 簡單解析（假設格式：Node X: ...）
def parse_simple_graph(text):
    G = nx.DiGraph()
    lines = text.split('\n')

    for line in lines:
        match = re.match(r'(\d+)[\.\):]?\s*(.+)', line.strip())
        if match:
            node_id = match.group(1)
            content = match.group(2)[:30]
            G.add_node(node_id, label=content)

            # 簡化：順序添加邊
            if len(G.nodes) > 1:
                prev_node = list(G.nodes)[-2]
                G.add_edge(prev_node, node_id)

    return G

G = parse_simple_graph(example['reasoning'])

# 視覺化
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, k=2)

nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=2000)
nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=15)

labels = nx.get_node_attributes(G, 'label')
nx.draw_networkx_labels(G, pos, labels, font_size=8)

plt.title("SGR Reasoning Graph Example")
plt.axis('off')
plt.tight_layout()
plt.savefig('reasoning_graph_example.png', dpi=300)
print("\n✅ 圖片已保存: reasoning_graph_example.png")
EOF

python visualize_reasoning.py
```

---

## Phase 7: 部署 Adapter 到 vLLM 推理服務

訓練完成後，將 LoRA adapter 部署到 vLLM 進行高效推理。

### 步驟 7.1：驗證 Adapter 產出

```bash
# 確認訓練產出
ls -lh /workspace/outputs/qwen3_sgr_lora/

# 應該包含：
# - adapter_config.json
# - adapter_model.safetensors
# - (可選) training_args.bin
```

### 步驟 7.2：啟動 vLLM 並載入 Adapter

```bash
# 方式 A：單一 adapter（推薦）
docker run -d --name vllm-sgr \
  --gpus all \
  -v /workspace/outputs:/adapters \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules sgr=/adapters/qwen3_sgr_lora \
    --max-lora-rank 64 \
    --gpu-memory-utilization 0.85

# 方式 B：多 adapter A/B 測試
docker run -d --name vllm-multi \
  --gpus all \
  -v /workspace/outputs:/adapters \
  -p 8000:8000 \
  eugr/spark-vllm-docker:latest \
  python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-Coder-Next \
    --enable-lora \
    --lora-modules \
      sgr-v1=/adapters/qwen3_sgr_lora_v1 \
      sgr-v2=/adapters/qwen3_sgr_lora_v2 \
    --max-lora-rank 64
```

### 步驟 7.3：測試 Adapter 推理

```bash
# 測試基礎模型
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Coder-Next",
    "messages": [{"role": "user", "content": "解釋快速排序"}]
  }'

# 測試 SGR adapter
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sgr",
    "messages": [{"role": "user", "content": "解釋快速排序"}]
  }'
```

### 步驟 7.4：自動化比較測試

```bash
# 使用提供的測試腳本
python /workspace/SGR-Self-Graph-Reasoning/test_adapter_vllm.py \
  --base-url http://localhost:8000/v1 \
  --base-model Qwen/Qwen3-Coder-Next \
  --adapter-model sgr

# 腳本會自動比較：
# - 推理結構化程度
# - 推理詞彙使用頻率
# - 回答長度和深度
```

**詳細部署指南**：參考 `DEPLOY_ADAPTER_TO_VLLM.md`

---

## 🎓 學習要點與下一步

### 你學到了什麼？

1. ✅ **訓練 vs 推理框架差異**：PyTorch+Transformers（訓練） vs vLLM（推理）
2. ✅ **LoRA 訓練機制**：只訓練適配器，不動原始模型
3. ✅ **DGX Spark 特性**：ARM + Blackwell 需要特殊 PyTorch
4. ✅ **評估方法論**：基線 vs. 微調的多維度對比
5. ✅ **SGR 效果**：從線性推理 → 結構化圖推理
6. ✅ **Adapter 部署**：vLLM 動態載入 LoRA adapter

### 預期發現

- **通用推理任務**：準確率提升 10-20%
- **推理圖生成**：從 20% → 80-90%
- **思考深度**：推理步驟從 1-2 步 → 5-8 步
- **Adapter 影響**：推理速度幾乎無損（< 5% overhead）

### 如果效果不理想

**調整方向**：
1. 增加 LoRA rank (64 → 128)
2. 調整學習率 (2e-5 → 1e-5)
3. 增加訓練 epochs (3 → 5)
4. 準備編碼任務特化數據
5. 檢查測試案例複雜度（SGR 對簡單問答提升有限）

### 完整工作流程回顧

```
1. 環境配置 → NGC PyTorch 容器 + Transformers >= 5.0
2. 數據準備 → 85/10/5 分割（8,387/1,162/320）
3. 基線評估 → 記錄未訓練模型表現
4. LoRA 訓練 → QLoRA 4-bit + SGR 數據
5. 訓練後評估 → 比較基線差異
6. 推理圖視覺化 → 驗證圖結構生成
7. vLLM 部署 → 動態載入 adapter 推理
```

---

## 📚 相關文件

- **環境測試**: `test_qwen_load.py`
- **訓練配置**: `SETUP_QWEN3.md`
- **評估計畫**: `EVALUATION_PLAN.md`
- **Adapter 部署**: `DEPLOY_ADAPTER_TO_VLLM.md` ⭐
- **vLLM 測試**: `test_adapter_vllm.py`
- **SGR 分析**: 參考 vault 中 `sgr-self-graph-reasoning-analysis.md`

---

## 📞 需要幫助？

常見問題：
- 訓練卡住 → 檢查 `nvidia-smi`
- OOM 錯誤 → 降低 `batch_size`
- 效果不佳 → 檢查數據質量和測試案例複雜度
- Adapter 載入失敗 → 確認 `--max-lora-rank` >= 訓練時的 `lora_r`
- 推理差異不明顯 → 使用更複雜的推理任務測試

---

*逐步操作指南 v1.1 - 專為 DGX Spark 優化（新增 vLLM 部署指南）*
