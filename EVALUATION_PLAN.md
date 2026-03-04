# SGR + Qwen3-Coder-Next 評估計劃

## 評估目標

對比 **微調前** vs **微調後** 在以下維度的差異：
1. **通用推理能力**（SGR 數據集）
2. **編碼任務表現**（HumanEval, MBPP）
3. **推理圖質量**（結構化程度、邏輯一致性）
4. **實際應用效果**（真實編碼場景）

---

## 評估方案 A：數據分割評估

### 1. 數據劃分

```python
# 建議的分割比例
from sklearn.model_selection import train_test_split
import pandas as pd

# 載入數據
df = pd.read_csv('data/datasets/training_data/graph_reasoning_data.csv')

# 分層分割（確保問題類型均衡）
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

print(f"訓練集: {len(train_df)} 筆 (70%)")
print(f"驗證集: {len(val_df)} 筆 (15%)")
print(f"測試集: {len(test_df)} 筆 (15%)")

# 保存
train_df.to_csv('data/datasets/training_data/train.csv', index=False)
val_df.to_csv('data/datasets/training_data/val.csv', index=False)
test_df.to_csv('data/datasets/training_data/test.csv', index=False)
```

### 2. 評估指標

**A. 答案準確率**
```python
def evaluate_accuracy(model, test_loader):
    """
    計算最終答案的準確率
    """
    correct = 0
    total = 0

    for batch in test_loader:
        results = model.inference(batch)
        predictions = results['answer']
        labels = batch['label']

        for pred, label in zip(predictions, labels):
            if normalize_answer(pred) == normalize_answer(label):
                correct += 1
            total += 1

    accuracy = correct / total
    return accuracy

# 微調前
baseline_acc = evaluate_accuracy(base_model, test_loader)

# 微調後
finetuned_acc = evaluate_accuracy(finetuned_model, test_loader)

print(f"Baseline: {baseline_acc:.2%}")
print(f"Fine-tuned: {finetuned_acc:.2%}")
print(f"Improvement: {(finetuned_acc - baseline_acc):.2%}")
```

**B. 推理圖生成率**
```python
def evaluate_reasoning_generation(model, test_loader):
    """
    檢查模型是否能生成有效的推理圖
    """
    valid_reasoning = 0
    total = 0

    for batch in test_loader:
        results = model.inference(batch)

        for reasoning in results['reasoning']:
            # 檢查是否包含推理圖結構
            if has_valid_graph_structure(reasoning):
                valid_reasoning += 1
            total += 1

    generation_rate = valid_reasoning / total
    return generation_rate

def has_valid_graph_structure(text):
    """檢查是否包含節點和依賴關係"""
    # 簡化版：檢查是否包含節點標記
    import re
    node_pattern = r'(?:Node|Step|\d+\.)'
    matches = re.findall(node_pattern, text)
    return len(matches) >= 3  # 至少 3 個推理步驟
```

---

## 評估方案 B：多維度評估（推薦）

### 1. SGR 數據集評估（內部一致性）

**使用全部 9,869 筆數據訓練**，然後在 **benchmark 數據集** 上評估：

```python
# SGR 原始 benchmark（未用於訓練）
benchmarks = [
    'data/datasets/benchmarks/logiqa-test',
    'data/datasets/benchmarks/aiw',
    'data/datasets/benchmarks/lsat_ar',
    'data/datasets/benchmarks/medqa',
    'data/datasets/benchmarks/mathqa'
]

results = {}
for benchmark in benchmarks:
    baseline_score = evaluate(base_model, benchmark)
    finetuned_score = evaluate(finetuned_model, benchmark)

    results[benchmark] = {
        'baseline': baseline_score,
        'finetuned': finetuned_score,
        'improvement': finetuned_score - baseline_score
    }

# 輸出對比表
import pandas as pd
df_results = pd.DataFrame(results).T
print(df_results)
```

**優點**：
- ✅ 最大化訓練數據（全部 9,869 筆）
- ✅ 使用獨立的 benchmark 避免過擬合
- ✅ 多領域評估（邏輯、醫學、數學）

---

### 2. 編碼任務評估（HumanEval）

**關鍵問題**：SGR 訓練數據是通用推理，但我們要測試編碼能力。

```python
# 使用 HumanEval 基準測試
from human_eval.data import write_jsonl, read_problems
from human_eval.evaluation import evaluate_functional_correctness

# 生成代碼
problems = read_problems()

def generate_solutions(model, problems):
    """生成 HumanEval 問題的解答"""
    solutions = []

    for task_id, problem in problems.items():
        prompt = problem['prompt']

        # 構建輸入
        input_data = {
            'input_text': [f"Complete this Python function:\n{prompt}"]
        }

        # 生成
        result = model.inference(input_data)

        solutions.append({
            'task_id': task_id,
            'completion': result['answer'][0],
            'reasoning': result['reasoning'][0]  # 額外記錄推理過程
        })

    return solutions

# 評估
baseline_solutions = generate_solutions(base_model, problems)
finetuned_solutions = generate_solutions(finetuned_model, problems)

# 計算 pass@k
baseline_results = evaluate_functional_correctness('baseline.jsonl')
finetuned_results = evaluate_functional_correctness('finetuned.jsonl')

print(f"Baseline pass@1: {baseline_results['pass@1']:.2%}")
print(f"Fine-tuned pass@1: {finetuned_results['pass@1']:.2%}")
```

---

### 3. 推理圖質量評估（定性分析）

**維度 A：結構化程度**

```python
def evaluate_graph_quality(reasoning_text):
    """
    評估推理圖的結構化程度
    """
    metrics = {}

    # 1. 節點數量
    nodes = extract_nodes(reasoning_text)
    metrics['num_nodes'] = len(nodes)

    # 2. 依賴關係明確性
    edges = extract_dependencies(reasoning_text)
    metrics['num_edges'] = len(edges)
    metrics['avg_dependencies'] = len(edges) / len(nodes) if nodes else 0

    # 3. 邏輯一致性（無循環依賴）
    import networkx as nx
    G = build_graph(nodes, edges)
    metrics['is_dag'] = nx.is_directed_acyclic_graph(G)

    # 4. 覆蓋度（所有節點是否連通）
    metrics['is_connected'] = nx.is_weakly_connected(G)

    return metrics

# 對比微調前後
baseline_quality = [evaluate_graph_quality(r) for r in baseline_reasonings]
finetuned_quality = [evaluate_graph_quality(r) for r in finetuned_reasonings]

# 統計分析
import numpy as np
print("平均節點數:")
print(f"  Baseline: {np.mean([m['num_nodes'] for m in baseline_quality]):.1f}")
print(f"  Fine-tuned: {np.mean([m['num_nodes'] for m in finetuned_quality]):.1f}")

print("DAG 結構比例:")
print(f"  Baseline: {np.mean([m['is_dag'] for m in baseline_quality]):.1%}")
print(f"  Fine-tuned: {np.mean([m['is_dag'] for m in finetuned_quality]):.1%}")
```

**維度 B：人工評估（抽樣）**

```python
# 隨機抽取 50 個案例進行人工評分
import random
sample_indices = random.sample(range(len(test_set)), 50)

evaluation_template = """
問題: {question}

【微調前推理】
{baseline_reasoning}

【微調後推理】
{finetuned_reasoning}

請評分（1-5 分）：
1. 推理完整性: ___
2. 邏輯一致性: ___
3. 結構清晰度: ___
4. 實用性: ___
"""

# 導出到 Excel 供人工評分
import pandas as pd
df_eval = pd.DataFrame([
    {
        'question': test_set[i]['question'],
        'baseline_reasoning': baseline_results[i]['reasoning'],
        'finetuned_reasoning': finetuned_results[i]['reasoning'],
        'baseline_answer': baseline_results[i]['answer'],
        'finetuned_answer': finetuned_results[i]['answer'],
        'ground_truth': test_set[i]['label']
    }
    for i in sample_indices
])

df_eval.to_excel('manual_evaluation.xlsx', index=False)
print("已導出 manual_evaluation.xlsx，請人工評分")
```

---

### 4. 實際應用場景測試

**設計 10 個真實編碼任務**，涵蓋不同類型：

```python
real_world_tasks = [
    {
        'type': 'algorithm',
        'task': '設計一個 LRU Cache，要求 O(1) 的 get 和 put 操作',
        'expected_reasoning_nodes': ['分析需求', '選擇數據結構', '實現細節', '複雜度驗證']
    },
    {
        'type': 'architecture',
        'task': '一個電商系統需要從單體架構遷移到微服務，請分析拆分策略',
        'expected_reasoning_nodes': ['識別領域邊界', '分析服務依賴', '選擇通訊方式', '數據一致性策略']
    },
    {
        'type': 'refactoring',
        'task': '這段代碼有嚴重的性能問題，請提出重構方案：\n[代碼片段]',
        'expected_reasoning_nodes': ['識別瓶頸', '分析根因', '設計優化方案', '驗證方法']
    },
    {
        'type': 'debugging',
        'task': '這個 API 在高並發下偶爾返回錯誤，請診斷問題',
        'expected_reasoning_nodes': ['假設可能原因', '排查步驟', '驗證假設', '修復方案']
    },
    # ... 6 個更多任務
]

def evaluate_real_world(model, tasks):
    """評估真實場景表現"""
    results = []

    for task in tasks:
        result = model.inference({'input_text': [task['task']]})

        # 檢查是否包含預期的推理節點
        reasoning = result['reasoning'][0]
        coverage = sum(
            1 for node in task['expected_reasoning_nodes']
            if any(keyword in reasoning.lower() for keyword in node.split())
        ) / len(task['expected_reasoning_nodes'])

        results.append({
            'task_type': task['type'],
            'task': task['task'],
            'reasoning': reasoning,
            'answer': result['answer'][0],
            'reasoning_coverage': coverage
        })

    return results

baseline_real = evaluate_real_world(base_model, real_world_tasks)
finetuned_real = evaluate_real_world(finetuned_model, real_world_tasks)

# 對比分析
for i, task in enumerate(real_world_tasks):
    print(f"\n{'='*60}")
    print(f"任務 {i+1}: {task['type']}")
    print(f"推理覆蓋度:")
    print(f"  Baseline: {baseline_real[i]['reasoning_coverage']:.1%}")
    print(f"  Fine-tuned: {finetuned_real[i]['reasoning_coverage']:.1%}")
```

---

## 評估方案 C：混合策略（最推薦）

**結合 A 和 B 的優點**：

```
1. SGR 數據集（9,869 筆）
   ├─ 訓練：85% (~8,389 筆)
   ├─ 驗證：10% (~987 筆)  # 訓練中早停用
   └─ 測試：5% (~493 筆)   # 最終內部評估

2. SGR Benchmarks（獨立數據）
   └─ LogiQA, AIW, LSAT, MedQA, MathQA

3. 編碼任務基準
   ├─ HumanEval (164 題)
   ├─ MBPP (500 題)
   └─ 自定義真實場景 (10 題)

4. 推理圖質量
   ├─ 自動指標（節點數、DAG、連通性）
   └─ 人工評估（50 個抽樣）
```

**理由**：
- ✅ 保留 85% 數據訓練（vs 70%），提升效果
- ✅ 多維度評估，全面了解提升
- ✅ 既有定量指標，也有定性分析

---

## 實施步驟

### 步驟 1：準備數據（訓練前）

```bash
cd /home/jeff/Documents/SGR-Self-Graph-Reasoning

# 創建數據分割腳本
python3 << 'EOF'
import pandas as pd
from sklearn.model_selection import train_test_split

# 載入數據
df = pd.read_csv('data/datasets/training_data/graph_reasoning_data.csv')
print(f"總數據量: {len(df)} 筆")

# 85/10/5 分割
train_df, temp_df = train_test_split(df, test_size=0.15, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.33, random_state=42)  # 0.33 * 0.15 ≈ 0.05

print(f"\n訓練集: {len(train_df)} 筆 ({len(train_df)/len(df)*100:.1f}%)")
print(f"驗證集: {len(val_df)} 筆 ({len(val_df)/len(df)*100:.1f}%)")
print(f"測試集: {len(test_df)} 筆 ({len(test_df)/len(df)*100:.1f}%)")

# 保存
train_df.to_csv('data/datasets/training_data/train_85.csv', index=False)
val_df.to_csv('data/datasets/training_data/val_10.csv', index=False)
test_df.to_csv('data/datasets/training_data/test_5.csv', index=False)

print("\n✅ 數據分割完成")
EOF
```

### 步驟 2：基線評估（訓練前）

```bash
# 創建基線評估腳本
cat > evaluate_baseline.py << 'EOF'
from model.reasoningLLM import ReasoningLLM
from src.config import parse_args
import pandas as pd
import json
import sys

# 設置參數
sys.argv = ['evaluate.py', '--llm_model_name', 'qwen3_coder_next']
args = parse_args()

# 載入未微調的模型
print("載入基礎模型...")
model = ReasoningLLM(args)

# 載入測試集
test_df = pd.read_csv('data/datasets/training_data/test_5.csv')
print(f"測試集大小: {len(test_df)} 筆")

# 評估
results = []
for idx, row in test_df.iterrows():
    print(f"評估 {idx+1}/{len(test_df)}...", end='\r')

    result = model.inference({
        'input_text': [row['Question']]
    })

    results.append({
        'question': row['Question'],
        'reasoning': result['reasoning'][0],
        'answer': result['answer'][0],
        'ground_truth': row['Label']
    })

# 保存基線結果
with open('baseline_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n✅ 基線評估完成，結果保存到 baseline_results.json")
EOF

python3 evaluate_baseline.py
```

### 步驟 3：訓練模型

```bash
# 修改訓練腳本使用 train_85.csv
# （見之前的 run_qwen3.sh）
./run_qwen3.sh
```

### 步驟 4：微調後評估

```bash
# 創建微調後評估腳本
cat > evaluate_finetuned.py << 'EOF'
from model.reasoningLLM import ReasoningLLM
from src.config import parse_args
import pandas as pd
import json
import sys

sys.argv = ['evaluate.py', '--llm_model_name', 'qwen3_coder_next']
args = parse_args()

print("載入微調後的模型...")
model = ReasoningLLM(args)
model.load_lora('./outputs/qwen3_sgr/best_model')

# 載入測試集
test_df = pd.read_csv('data/datasets/training_data/test_5.csv')

# 評估（同基線）
results = []
for idx, row in test_df.iterrows():
    print(f"評估 {idx+1}/{len(test_df)}...", end='\r')

    result = model.inference({
        'input_text': [row['Question']]
    })

    results.append({
        'question': row['Question'],
        'reasoning': result['reasoning'][0],
        'answer': result['answer'][0],
        'ground_truth': row['Label']
    })

with open('finetuned_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n✅ 微調後評估完成，結果保存到 finetuned_results.json")
EOF

python3 evaluate_finetuned.py
```

### 步驟 5：對比分析

```bash
cat > compare_results.py << 'EOF'
import json
import pandas as pd
from difflib import SequenceMatcher

# 載入結果
with open('baseline_results.json') as f:
    baseline = json.load(f)
with open('finetuned_results.json') as f:
    finetuned = json.load(f)

# 計算準確率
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

print("=" * 60)
print("評估結果對比")
print("=" * 60)
print(f"\n答案準確率:")
print(f"  Baseline:   {baseline_correct}/{len(baseline)} ({baseline_correct/len(baseline)*100:.1f}%)")
print(f"  Fine-tuned: {finetuned_correct}/{len(finetuned)} ({finetuned_correct/len(finetuned)*100:.1f}%)")
print(f"  提升:       {(finetuned_correct - baseline_correct)/len(baseline)*100:+.1f}%")

# 推理圖生成統計
def has_reasoning(text):
    return len(text.strip()) > 50  # 簡化判斷

baseline_has_reasoning = sum(1 for b in baseline if has_reasoning(b['reasoning']))
finetuned_has_reasoning = sum(1 for f in finetuned if has_reasoning(f['reasoning']))

print(f"\n推理圖生成率:")
print(f"  Baseline:   {baseline_has_reasoning}/{len(baseline)} ({baseline_has_reasoning/len(baseline)*100:.1f}%)")
print(f"  Fine-tuned: {finetuned_has_reasoning}/{len(finetuned)} ({finetuned_has_reasoning/len(finetuned)*100:.1f}%)")

# 推理圖長度統計
baseline_lengths = [len(b['reasoning']) for b in baseline]
finetuned_lengths = [len(f['reasoning']) for f in finetuned]

import numpy as np
print(f"\n推理圖平均長度:")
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
print("\n✅ 詳細對比已導出到 detailed_comparison.xlsx")
print("=" * 60)
EOF

python3 compare_results.py
```

---

## 預期結果

根據 SGR 論文，預期提升：

| 指標 | Baseline | Fine-tuned | 提升 |
|------|----------|------------|------|
| 答案準確率 | 45-50% | 55-65% | +10-15% |
| 推理圖生成率 | 20-30% | 80-90% | +50-60% |
| 推理步驟數 | 1-2 步 | 5-8 步 | +4-6 步 |
| 邏輯一致性 | 中 | 高 | 顯著提升 |

**編碼任務（HumanEval）**：
- Baseline: ~40-45% (Qwen3-Coder-Next 原始)
- Fine-tuned: 預期持平或略降（因為用通用推理數據訓練）
- 推理圖質量: 預期提升（即使答案不變，推理過程更清晰）

---

## 總結：推薦方案

**採用混合策略 C**：

```
數據使用：
├─ SGR 訓練集：85% (8,389 筆) ← 最大化訓練數據
├─ SGR 驗證集：10% (987 筆)   ← 早停與調參
└─ SGR 測試集：5% (493 筆)    ← 內部評估

評估維度：
├─ SGR 內部測試集（定量）
├─ SGR Benchmarks（外部驗證）
├─ HumanEval（編碼能力）
└─ 真實場景任務（定性）
```

**理由**：
1. 85% 訓練數據比 70% 更充分
2. 多維度評估避免過擬合
3. 既測試通用推理，也測試編碼能力
4. 平衡定量與定性分析

需要我幫你生成完整的評估腳本嗎？
