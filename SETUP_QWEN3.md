# Qwen3-Coder-Next + SGR 設置指南

## 前置條件

- DGX Spark 系統（已安裝 CUDA）
- Hugging Face Token（用於下載模型）
- 至少 200 GB 可用空間

---

## 步驟 1：環境設置

### 1.1 創建 Conda 環境（推薦）

```bash
# 創建新環境
conda create -n sgr-qwen python=3.10 -y
conda activate sgr-qwen

# 或使用 venv
python3 -m venv sgr-env
source sgr-env/bin/activate
```

### 1.2 安裝依賴

```bash
# 進入 SGR 目錄
cd /home/jeff/Documents/SGR-Self-Graph-Reasoning

# 安裝 PyTorch（CUDA 12.1 版本，根據你的 CUDA 版本調整）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安裝 SGR 依賴
pip install -r requirements.txt

# 額外安裝量化支援
pip install bitsandbytes accelerate
```

---

## 步驟 2：配置 Hugging Face

```bash
# 設置 Token（替換為你的 token）
export HUGGINGFACE_HUB_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"

# 或永久設置
echo 'export HUGGINGFACE_HUB_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"' >> ~/.bashrc
source ~/.bashrc

# 登入 Hugging Face CLI
huggingface-cli login
```

---

## 步驟 3：驗證 Qwen3-Coder-Next 載入

### 3.1 快速測試

```bash
python3 test_qwen_load.py
```

預期輸出：
```
============================================================
測試 Qwen3-Coder-Next 載入
============================================================

1. 載入 Tokenizer: Qwen/Qwen3-Coder-Next
✅ Tokenizer 載入成功
   詞彙大小: 151936
   ...

2. 檢查 GPU 可用性
✅ 檢測到 2 個 GPU
   GPU 0: NVIDIA DGX Spark, 128.00 GB
   GPU 1: NVIDIA DGX Spark, 128.00 GB

3. 載入模型（僅檢查架構，不載入權重）
✅ 模型配置載入成功
   架構: qwen2
   ...

============================================================
✅ 所有檢查通過！Qwen3-Coder-Next 可以使用
============================================================
```

### 3.2 測試推理（可選）

```bash
python3 << 'EOF'
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen3-Coder-Next"

print("載入 4-bit 量化模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    load_in_4bit=True,
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

prompt = "Write a Python function to reverse a linked list:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

print(f"\n輸入: {prompt}")
print("生成中...")

outputs = model.generate(**inputs, max_new_tokens=100)
result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n輸出:\n{result}")
EOF
```

---

## 步驟 4：檢查訓練數據

```bash
# 查看數據集大小
wc -l data/datasets/training_data/graph_reasoning_data.csv

# 預覽數據格式
head -3 data/datasets/training_data/graph_reasoning_data.csv

# 檢查數據欄位
python3 << 'EOF'
import pandas as pd
df = pd.read_csv('data/datasets/training_data/graph_reasoning_data.csv')
print(f"數據集大小: {len(df)} 筆")
print(f"\n欄位: {df.columns.tolist()}")
print(f"\n前 2 筆範例:")
print(df.head(2))
EOF
```

---

## 步驟 5：配置訓練參數

### 5.1 修改配置文件

編輯 `src/config.py`：

```python
# 修改預設模型為 Qwen3
parser.add_argument("--llm_model_name", type=str, default="qwen3_coder_next")

# 調整 LoRA 參數（更高 rank 以適應 80B 模型）
parser.add_argument("--lora_r", type=int, default=64)  # 從 8 提升到 64
parser.add_argument("--lora_alpha", type=int, default=128)  # 從 16 提升到 128

# 調整 batch size（視記憶體調整）
parser.add_argument("--batch_size", type=int, default=2)  # 從 8 降低到 2
parser.add_argument("--grad_steps", type=int, default=16)  # 從 4 提升到 16
```

### 5.2 創建訓練腳本

編輯 `run_qwen3.sh`：

```bash
#!/bin/bash

export HUGGINGFACE_HUB_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"
export CUDA_VISIBLE_DEVICES=0,1  # 使用兩張 GPU

python train.py \
  --llm_model_name qwen3_coder_next \
  --dataset_name logiqa \
  --num_epochs 3 \
  --batch_size 2 \
  --grad_steps 16 \
  --learning_rate 2e-5 \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --lora_target_modules q_proj k_proj v_proj o_proj \
  --max_txt_len 2048 \
  --max_new_tokens 1024 \
  --output_dir ./outputs/qwen3_sgr \
  --project_name SGR_Qwen3 \
  --seed 42

echo "訓練完成！"
```

```bash
chmod +x run_qwen3.sh
```

---

## 步驟 6：開始訓練

### 6.1 監控記憶體（新終端）

```bash
# 即時監控 GPU 記憶體
watch -n 1 nvidia-smi
```

### 6.2 啟動訓練

```bash
# 方法 1：直接執行
./run_qwen3.sh

# 方法 2：使用 tmux（推薦，避免中斷）
tmux new -s sgr_train
./run_qwen3.sh
# Ctrl+B 然後 D 退出 tmux
# tmux attach -t sgr_train  # 重新連接

# 方法 3：背景執行並記錄 log
nohup ./run_qwen3.sh > training.log 2>&1 &
tail -f training.log  # 查看進度
```

### 6.3 預期訓練時間

```
數據量: 9,869 筆
Batch size: 2
Gradient accumulation: 16
Epochs: 3

預估時間:
- 每步: ~10-15 秒
- 每 epoch: ~3-4 小時
- 總計: ~10-12 小時
```

---

## 步驟 7：測試微調後的模型

### 7.1 載入 LoRA 適配器

```python
from model.reasoningLLM import ReasoningLLM
from src.config import parse_args
import sys

# 設置參數
sys.argv = [
    'test.py',
    '--llm_model_name', 'qwen3_coder_next',
    '--lora_r', '64',
    '--lora_alpha', '128'
]
args = parse_args()

# 載入模型
model = ReasoningLLM(args)

# 載入微調後的 LoRA 權重
checkpoint_path = "./outputs/qwen3_sgr/best_model"
model.load_lora(checkpoint_path)

# 測試推理
test_data = {
    "input_text": [
        "Explain the difference between binary search and linear search."
    ]
}

result = model.inference(test_data)
print("Reasoning Graph:")
print(result['reasoning'][0])
print("\nAnswer:")
print(result['answer'][0])
```

### 7.2 評估編碼任務

創建 `test_coding.py`：

```python
from model.reasoningLLM import ReasoningLLM
from src.config import parse_args
import sys

sys.argv = ['test.py', '--llm_model_name', 'qwen3_coder_next']
args = parse_args()

model = ReasoningLLM(args)
model.load_lora("./outputs/qwen3_sgr/best_model")

# 編碼任務測試
coding_tasks = [
    "Design an LRU Cache with O(1) operations",
    "Implement a thread-safe singleton pattern in Python",
    "Optimize this SQL query for better performance: SELECT * FROM users WHERE age > 18"
]

for i, task in enumerate(coding_tasks, 1):
    print(f"\n{'='*60}")
    print(f"Task {i}: {task}")
    print('='*60)

    result = model.inference({"input_text": [task]})

    print("\n📊 Reasoning Graph:")
    print(result['reasoning'][0])

    print("\n💡 Answer:")
    print(result['answer'][0])
```

---

## 步驟 8：視覺化推理圖（簡化版）

### 8.1 安裝視覺化依賴

```bash
pip install networkx matplotlib graphviz
```

### 8.2 創建視覺化腳本

創建 `visualize_reasoning.py`：

```python
import re
import networkx as nx
import matplotlib.pyplot as plt

def parse_reasoning_graph(reasoning_text):
    """
    解析推理文本，提取節點和依賴關係
    假設格式：Node X (depends on Y, Z): Description
    """
    G = nx.DiGraph()

    # 簡化版：用正則提取節點
    node_pattern = r'Node (\d+)(?:\s*\(depends on ([^\)]+)\))?\s*:\s*(.+)'

    for match in re.finditer(node_pattern, reasoning_text, re.MULTILINE):
        node_id = f"N{match.group(1)}"
        dependencies = match.group(2)
        description = match.group(3).strip()

        # 添加節點
        G.add_node(node_id, label=description[:30] + "...")

        # 添加邊（依賴關係）
        if dependencies:
            for dep in dependencies.split(','):
                dep = dep.strip()
                dep_id = f"N{dep}" if dep.isdigit() else dep
                G.add_edge(dep_id, node_id)

    return G

def visualize_graph(G, title="Reasoning Graph"):
    """視覺化推理圖"""
    plt.figure(figsize=(12, 8))

    # 使用層次化佈局
    pos = nx.spring_layout(G, k=2, iterations=50)

    # 繪製節點
    nx.draw_networkx_nodes(G, pos, node_color='lightblue',
                           node_size=3000, alpha=0.9)

    # 繪製邊
    nx.draw_networkx_edges(G, pos, edge_color='gray',
                           arrows=True, arrowsize=20, width=2)

    # 繪製標籤
    labels = nx.get_node_attributes(G, 'label')
    nx.draw_networkx_labels(G, pos, labels, font_size=8)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('reasoning_graph.png', dpi=300, bbox_inches='tight')
    print("✅ 圖片已保存: reasoning_graph.png")
    plt.show()

# 使用範例
if __name__ == "__main__":
    # 測試範例
    reasoning_text = """
Node 1: Identify that we need O(1) read and write operations
Node 2 (depends on 1): Consider using HashMap for O(1) lookup
Node 3 (depends on 1): Need to track access order for LRU
Node 4 (depends on 2, 3): Combine HashMap with Doubly Linked List
Node 5 (depends on 4): HashMap stores key->node mapping
Node 6 (depends on 4): Linked List maintains access order
Node 7 (depends on 5, 6): Implement get() operation
Node 8 (depends on 5, 6): Implement put() operation
    """

    G = parse_reasoning_graph(reasoning_text)
    visualize_graph(G, "LRU Cache Design - Reasoning Graph")
```

---

## 記憶體監控與調優

### 如果遇到 OOM (Out of Memory)

**調整方案（按順序嘗試）**：

1. **降低 batch size**
   ```bash
   --batch_size 1  # 從 2 降到 1
   ```

2. **減少序列長度**
   ```bash
   --max_txt_len 1024  # 從 2048 降到 1024
   ```

3. **降低 LoRA rank**
   ```bash
   --lora_r 32  # 從 64 降到 32
   ```

4. **使用梯度檢查點**
   在 `model/reasoningLLM.py` 中啟用：
   ```python
   model.gradient_checkpointing_enable()
   ```

5. **DeepSpeed ZeRO**（進階）
   ```bash
   pip install deepspeed
   # 使用 ZeRO Stage 2 配置
   ```

---

## 故障排除

### 問題 1：模型下載失敗

```bash
# 方法 1：使用鏡像
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen3-Coder-Next

# 方法 2：手動下載
git lfs install
git clone https://huggingface.co/Qwen/Qwen3-Coder-Next
```

### 問題 2：CUDA 版本不匹配

```bash
# 檢查 CUDA 版本
nvidia-smi
nvcc --version

# 安裝對應版本的 PyTorch
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 問題 3：推理圖格式不符預期

SGR 輸出的推理圖是自由文本格式，不一定嚴格遵循 "Node X:" 結構。需要：
- 檢查實際輸出格式
- 調整解析正則表達式
- 或使用 LLM 後處理成結構化格式

---

## 檢查清單

訓練前：
- [ ] 環境安裝完成（PyTorch, transformers, PEFT）
- [ ] Hugging Face Token 設置
- [ ] GPU 可見（nvidia-smi 正常）
- [ ] 模型配置載入成功（test_qwen_load.py）
- [ ] 訓練數據可訪問（9,869 筆）

訓練中：
- [ ] 記憶體使用 < 250 GB
- [ ] Loss 正常下降
- [ ] 無頻繁 OOM 錯誤

訓練後：
- [ ] LoRA 權重保存成功
- [ ] 推理測試通過
- [ ] 可生成 <reasoning> 和 <answer>
- [ ] 編碼任務效果提升

---

## 下一步

完成訓練後：
1. 評估編碼任務效果（HumanEval, MBPP）
2. 對比微調前後差異
3. 分析推理圖質量
4. 決定是否需要編碼特化數據

---

*Qwen3-Coder-Next + SGR 設置指南 v1.0*
