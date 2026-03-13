# Training vs Benchmark Data Contamination Analysis

Date: 2026-03-11 (initial), 2026-03-13 (updated with LCL eval verification)
Branch: `feat/unsloth-bf16-lora` (`e47515b2`)

## Overview

This document analyzes potential data leakage between training data and evaluation benchmarks used in the SGR (Self-Graph Reasoning) project.

## Data Sources

### Training Data

| File | Samples | Description |
|------|---------|-------------|
| `data/datasets/training_data/graph_reasoning_data.csv` | 9,869 | LogiQA questions enhanced with GPT-4o graph reasoning paths |

### Curriculum Data

| Source | Samples | Origin |
|--------|---------|--------|
| `original_sft` | 8,816 | Derived from `graph_reasoning_data.csv` |
| `ProofWriter` | 360 | Synthetic logical reasoning benchmark |
| `ProntoQA` | 360 | Synthetic 1-hop propositional reasoning |

**File**: `data/datasets/curriculum/all_phases.csv` (9,536 total)

### Evaluation Benchmarks

| Benchmark | File | Samples |
|-----------|------|---------|
| LogiQA test | `data/datasets/benchmarks/logiqa/logiqa_test.csv` | 1,572 |
| AIW Easy | `data/datasets/benchmarks/aiw/AIW_easy.pkl` | 200 |
| AIW Hard | `data/datasets/benchmarks/aiw+/AIW_hard.pkl` | 192 |
| LSAT AR | `data/datasets/benchmarks/lsat_ar/lsat-ar.csv` | 230 |
| MedQA | `data/datasets/benchmarks/medqa/medqa.csv` | 1,273 |
| MathQA | `data/datasets/benchmarks/mathqa/mathqa.csv` | 2,985 |
| ProverQA Easy | `eval/data/easy.json` | 500 |
| ProverQA Medium | `eval/data/medium.json` | 500 |
| ProverQA Hard | `eval/data/hard.json` | 500 |
| NSA-LR Test | `eval/data/nsalr-test.json` | 1,500 |

## Overlap Analysis Results

| Benchmark | Samples | Overlap | % | Status |
|-----------|---------|---------|---|--------|
| **LogiQA test** | 1,572 | **169** | **10.75%** | CONTAMINATED |
| ProverQA (all) | 1,500 | 0 | 0% | Clean |
| NSA-LR Test | 1,500 | 0 | 0% | Clean |
| AIW Easy | 200 | 0 | 0% | Clean |
| AIW Hard | 192 | 0 | 0% | Clean |
| LSAT AR | 230 | 0 | 0% | Clean |
| MedQA | 1,273 | 0 | 0% | Clean |
| MathQA | 2,985 | 0 | 0% | Clean |

## Key Findings

### 1. LogiQA Test Set Contamination

`graph_reasoning_data.csv` contains 169 questions (10.75%) that also appear in the LogiQA test set. All overlapping samples have matching ground-truth labels, confirming they are identical questions. This makes any LogiQA-based evaluation unreliable for reporting SGR capability.

Within the curriculum data, 133 of these contaminated samples appear in `original_sft` entries; the remaining 36 are only in the raw training CSV.

### 2. Current LPT Evaluation is Clean

The ProverQA (1,500 samples) and NSA-LR (1,500 samples) benchmarks used in the current LPT evaluation pipeline have **zero overlap** with any training data. Evaluation results from these benchmarks are methodologically sound.

### 3. ProntoQA ≠ ProverQA（名稱相似但完全不同）

| | ProntoQA (訓練用) | ProverQA (評估用) |
|---|---|---|
| 來源 | Saparov & He, 2022 | LPT paper (arXiv 2601.02902), 2025 |
| 實體類型 | 合成無意義詞（tumpus, grimpus, lempus） | 真實人名（Brecken, Desmond, Calliope） |
| 推理深度 | 1-2 hop | 1-9 hop（按 Easy/Medium/Hard 分級） |
| FOL 標注 | 無 | 有（`nl2fol`, `conclusion_fol`） |
| 文本重疊 | — | **零重疊，已確認** |

兩者來自不同研究團隊、不同年份、不同生成策略，無資料污染風險。

### 4. Curriculum Data Includes Benchmark Samples

The curriculum dataset incorporates 360 ProofWriter and 360 ProntoQA samples as training data. If either benchmark is used for evaluation in the future, results would be invalid without removing these samples first.

## LCL Evaluation Verification (2026-03-12)

LCL LoRA 評估使用 ProverQA + NSA-LR，驗證結果：

- **Skip-think (3,000 題)**: 三組 (baseline/old-lora/lcl-lora) label 分佈完全一致，0 個 invalid prediction
- **Thinking (200 題)**: 三組 label 分佈完全一致，0 個 invalid prediction
- **資料污染**: 與所有訓練資料零重疊，評估結果方法論可靠

詳細結果見 `docs/sgr-curriculum-learning-plan.md` 評估結果章節。

## Recommendations

1. **Do not use LogiQA for evaluation** in any published results, or explicitly disclose the 10.75% train-test overlap.
2. **Continue using ProverQA + NSA-LR** as the primary evaluation suite (confirmed clean).
3. **To remediate LogiQA contamination**: remove the 169 overlapping samples from `graph_reasoning_data.csv` and regenerate the curriculum dataset.
4. **Avoid evaluating on ProofWriter or ProntoQA benchmarks** unless the 720 curriculum samples sourced from them are excluded from training.
5. **ProntoQA (training) vs ProverQA (eval)**: despite similar names, these are completely independent datasets with zero overlap — no action needed.
