# SGR-Self-Graph-Reasoning

[![ArXiv](https://img.shields.io/badge/2601.03597-Arxiv?style=flat&logo=arxiv&logoColor=%23B31B1B&logoSize=auto&label=Arxiv&labelColor=%23FFFFFF&color=%23B31B1B&link=https%3A%2F%2Farxiv.org%2Fabs%2F2502.16514
)](https://arxiv.org/abs/2601.03597)

Self-Graph Reasoning (SGR) is a graph-structured reasoning framework designed to enhance the reasoning capabilities of large language models (LLMs) for general-domain question answering. Unlike traditional linear reasoning paradigms, SGR enables LLMs to explicitly represent their reasoning processes as structured graphs prior to producing final answers.

<p align="center">
  <img src="Figs/SGR.svg" style="max-width:100%; height:auto;">
</p>

## Qwen3.5-27B-SGR-LCL

Fine-tuned from **Qwen3.5-27B** using SGR + **Logical Curriculum Learning (LCL)** — a 4-phase progressive training approach based on LoCM (Logical Complexity Metric).

### Method

LCL addresses the observation that standard SGR training data (mean LoCM 23.33) skips foundational logic, causing LoRA degradation on simpler reasoning tasks. The curriculum progressively builds from basic to complex:

| Phase | LoCM Range | Data Source | Samples |
|-------|-----------|-------------|---------|
| 1 | 0-6 | ProntoQA + ProofWriter | 360 |
| 2 | 6-10 | ProntoQA + ProofWriter + SFT | 724 (cumulative) |
| 3 | 10-15 | Original SFT | 996 (cumulative) |
| 4 | 15-30 | Original SFT | 9,536 (cumulative) |

Cross-phase warm start loads LoRA weights from previous phase's best checkpoint.

### Results (LPT Benchmark)

**Thinking mode (200 questions):**

| Dataset | Baseline | Old LoRA | SGR-LCL | vs Baseline |
|---------|----------|----------|---------|-------------|
| ProverQA Easy | 92.0% | 92.0% | **96.0%** | **+4.0%** |
| ProverQA Medium | 76.0% | 78.0% | **82.0%** | **+6.0%** |
| ProverQA Hard | 62.0% | 56.0% | **74.0%** | **+12.0%** |
| NSA-LR | 82.0% | 84.0% | **86.0%** | **+4.0%** |
| **Total** | **78.0%** | **77.5%** | **84.5%** | **+6.5%** |

**Skip-think mode (3,000 questions):**

| Dataset | Baseline | Old LoRA | SGR-LCL | vs Baseline |
|---------|----------|----------|---------|-------------|
| NSA-LR | 76.5% | 70.9% | **75.2%** | -1.3% |
| ProverQA Easy | 85.0% | 84.4% | **86.0%** | **+1.0%** |
| ProverQA Medium | 74.8% | 69.4% | **74.6%** | -0.2% |
| ProverQA Hard | 68.0% | 56.6% | **64.0%** | -4.0% |
| **Total** | **76.2%** | **70.5%** | **75.0%** | **-1.2%** |

Old LoRA degraded -5.7% in skip-think; LCL reduces this to -1.2% while improving thinking mode by +6.5%.

## Project Structure

```
SGR-Self-Graph-Reasoning/
├── data/
│   ├── build_curriculum_dataset.py  # LCL curriculum data builder
│   ├── utils/dataset.py             # Dataset loader (supports phase1, phase1+phase2, etc.)
│   ├── datasets/
│   │   ├── training_data/           # Original SFT data (9,869 samples)
│   │   ├── curriculum/              # LCL phase CSVs + manifest
│   │   └── benchmarks/              # LogiQA, AIW, LSAT-AR, MedQA, MathQA
│   └── graph_data_build.py          # SFT data generation pipeline
├── model/
│   ├── reasoningLLM.py              # LoRA model definition
│   └── trainer.py                   # Training loop with early stopping
├── src/
│   └── config.py                    # Hyperparameters (incl. --init_lora_from)
├── eval/
│   ├── run_lpt_eval.py              # LPT benchmark evaluation script
│   ├── data/                        # ProverQA + NSA-LR eval datasets
│   └── results/                     # All benchmark results (baseline, lora, lcl-lora)
├── docs/
│   ├── sgr-curriculum-learning-plan.md    # LCL training plan & full results
│   ├── data-contamination-analysis.md     # Train/test contamination audit
│   ├── inference-test-results.md          # Inference benchmark history
│   └── lora-gguf-inference.md             # LoRA GGUF deployment guide
├── train.py                         # Main training script
├── run_curriculum_training.sh       # 4-phase LCL training automation
├── run_qwen3.5_27b_unsloth.sh       # Single-phase Unsloth training
└── test.py                          # Original evaluation script
```

## Quick Start

### Training (LCL)

```bash
# Build curriculum dataset
./run_curriculum_training.sh --build-only

# Full 4-phase training (DGX Spark, ~24 hours)
screen -S lcl-train
./run_curriculum_training.sh

# Resume from specific phase
./run_curriculum_training.sh --phase 2
```

### Evaluation (LPT Benchmark)

```bash
# Skip-think evaluation (3000 questions, ~25 min)
bash eval/run_lcl_eval.sh

# Thinking-mode evaluation (200 questions, ~6 hours)
bash eval/run_lcl_thinking_eval.sh
```

### Inference (LoRA GGUF)

```bash
# Convert LoRA to GGUF
python3 ~/llama.cpp/convert_lora_to_gguf.py \
  outputs/qwen3.5-27b-sgr-lcl/phase4/.../best_model/ \
  --outfile ~/models/Qwen3.5-27B-SGR-LCL-lora.gguf

# Serve with llama-server
~/llama.cpp/build/bin/llama-server \
  -m ~/models/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf \
  --lora ~/models/Qwen3.5-27B-SGR-LCL-lora.gguf \
  -c 4096 -np 1
```

## Data Contamination

ProverQA + NSA-LR evaluation is confirmed clean (zero overlap with training data). See [docs/data-contamination-analysis.md](docs/data-contamination-analysis.md) for full audit.

## Citation

```bibtex
@article{chen2026chains,
  title={From Chains to Graphs: Self-Structured Reasoning for General-Domain LLMs},
  author={Chen, Yingjian and Liu, Haoran and Liu, Yinhong and Tong, Sherry T and Feng, Aosong and Lu, Jinghui and Zhang, Juntao and Iwasawa, Yusuke and Matsuo, Yutaka and Li, Irene},
  journal={arXiv preprint arXiv:2601.03597},
  year={2026}
}
```
