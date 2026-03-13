# LPT Benchmark Evaluation

基於 [Logical Phase Transitions](https://arxiv.org/abs/2601.02902) (arXiv 2601.02902) 的標準化邏輯推理評測。

## 概述

用 ProverQA (1,500 題) 和 NSA-LR (1,500 題) 共 3,000 題，對比 Qwen3.5-27B base 與 SGR LoRA 的邏輯推理能力。NSA-LR 每題有預計算的 LoCM 複雜度分數，可按 9 個 bin 分析 phase transition 行為。

## 資料集

| 資料集 | 題數 | 分類 | 複雜度 |
|--------|------|------|--------|
| ProverQA Easy | 500 | True/False/Unknown | 1-3 hop |
| ProverQA Medium | 500 | True/False/Unknown | 3-5 hop |
| ProverQA Hard | 500 | True/False/Unknown | 5-9 hop |
| NSA-LR Test | 1,500 | True/False/Unknown | LoCM 1.73-12.19 |

## 前置需求

```bash
pip install requests tqdm
```

## 使用步驟

### Step 1: 啟動 Baseline Server

```bash
~/llama.cpp/build/bin/llama-server \
    -m ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
    --host 127.0.0.1 --port 8090 \
    -c 4096 --n-predict 4096 -np 1
```

### Step 2: 跑 Baseline 評測

```bash
# 全量 (3,000 題，約 4-6 小時 @ 10 tok/s)
python eval/run_lpt_eval.py --tag baseline --port 8090

# 快速測試 (每個 dataset 取前 50 題)
python eval/run_lpt_eval.py --tag baseline --port 8090 --limit 50

# 只跑 ProverQA
python eval/run_lpt_eval.py --tag baseline --port 8090 --datasets proverqa

# 只跑 NSA-LR
python eval/run_lpt_eval.py --tag baseline --port 8090 --datasets nsalr
```

### Step 3: 切換到 LoRA Server

```bash
# 關掉 baseline server，啟動 LoRA server
~/llama.cpp/build/bin/llama-server \
    -m ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
    --lora ~/models/Qwen3.5-27B-SGR-lora.gguf \
    --host 127.0.0.1 --port 8090 \
    -c 4096 --n-predict 4096 -np 1
```

### Step 4: 跑 LoRA 評測

```bash
python eval/run_lpt_eval.py --tag lora --port 8090
```

### Step 5: 比較結果

```bash
python eval/run_lpt_eval.py --compare eval/results/baseline eval/results/lora
```

輸出範例：
```
======================================================================
  LPT Benchmark Comparison: baseline vs lora
======================================================================

Dataset                  N     baseline       lora    Delta
------------------------------------------------------------
nsalr                 1500       49.5%      51.2%    +1.7%
proverqa-easy          500       85.0%      86.2%    +1.2%
proverqa-medium        500       60.0%      62.4%    +2.4%
proverqa-hard          500       38.0%      39.5%    +1.5%
------------------------------------------------------------
TOTAL                 3000       55.6%      57.1%    +1.5%

  NSA-LR Complexity Bin Breakdown (LoCM)
  Bin   LoCM Range     N   baseline       lora    Delta
  -------------------------------------------------------
    1   1.7-  2.9    113      82.3%      83.2%    +0.9%
    2   2.9-  4.1    258      70.1%      72.5%    +2.4%
    ...
    9  11.0- 12.2     21      33.3%      38.1%    +4.8%
```

## 評測方法

- **Prompt**: Direct prompting (no CoT)，與論文一致
- **Temperature**: 0 (deterministic)
- **Answer parsing**: 提取 True/False/Unknown，fallback 到最後出現的關鍵字
- **Skip-think**: 用 `<think></think>` 跳過 Qwen3.5 內部 reasoning，節省 tokens
- **Resume**: 支援中斷後繼續，已完成的題目不重複

## CoT 模式

加 `--cot` 使用 Chain-of-Thought prompting（更慢但可能更準確）：

```bash
python eval/run_lpt_eval.py --tag baseline-cot --port 8090 --cot
```

## 檔案結構

```
eval/
├── README.md              # 本文件
├── run_lpt_eval.py        # 評測腳本
├── data/                  # 資料集
│   ├── easy.json          # ProverQA Easy (500)
│   ├── medium.json        # ProverQA Medium (500)
│   ├── hard.json          # ProverQA Hard (500)
│   └── nsalr-test.json    # NSA-LR Test (1500)
└── results/               # 結果輸出
    ├── baseline/
    │   ├── proverqa-easy_direct.jsonl
    │   ├── proverqa-medium_direct.jsonl
    │   ├── proverqa-hard_direct.jsonl
    │   ├── nsalr_direct.jsonl
    │   └── summary.json
    ├── lora/
    │   └── ...
    └── comparison_baseline_vs_lora.json
```

## 預估時間

| 模式 | 每題時間 | 3,000 題 |
|------|----------|----------|
| Direct (skip-think) | ~3-5 秒 | ~3-4 小時 |
| CoT | ~15-30 秒 | ~15-25 小時 |

建議先用 `--limit 50` 快速驗證腳本正常，再跑全量。
