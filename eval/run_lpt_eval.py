#!/usr/bin/env python3
"""
LPT Benchmark Evaluation for SGR LoRA vs Baseline

Runs ProverQA (easy/medium/hard) and NSA-LR test sets against
a llama-server OpenAI-compatible endpoint. Outputs per-question
results and summary statistics with complexity-bin breakdown.

Based on: "Logical Phase Transitions" (arXiv 2601.02902)

Usage:
    # Start server first:
    # llama-server -m model.gguf [--lora lora.gguf] --host 127.0.0.1 --port 8090 -c 4096 -np 1

    python eval/run_lpt_eval.py --tag baseline --port 8090
    python eval/run_lpt_eval.py --tag lora --port 8090

    # Compare results:
    python eval/run_lpt_eval.py --compare eval/results/baseline eval/results/lora
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests
from tqdm import tqdm


# --- Config ---

EVAL_DIR = Path(__file__).parent
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"

DATASETS = {
    "proverqa-easy":   DATA_DIR / "easy.json",
    "proverqa-medium": DATA_DIR / "medium.json",
    "proverqa-hard":   DATA_DIR / "hard.json",
    "nsalr":           DATA_DIR / "nsalr-test.json",
}

# LoCM complexity bins (9 bins, equal-width over NSA-LR complexity range 1.73-12.19)
NSALR_CMIN, NSALR_CMAX = 1.73, 12.19
NUM_BINS = 9


# --- Prompt Construction ---

def build_prompt(context: str, question: str) -> str:
    """Build a direct-answer prompt (no CoT) matching LPT paper protocol."""
    # Extract hypothesis from question
    hypothesis = question
    prefix = "Based on the above information, is the following statement true, false, or uncertain?"
    if prefix in question:
        hypothesis = question.split(prefix)[-1].strip().rstrip(".")

    return (
        f"Based only on the given premises, determine if the hypothesis is "
        f"True, False, or Unknown.\n\n"
        f"Premises: {context}\n\n"
        f"Hypothesis: {hypothesis}\n\n"
        f"Based strictly on the premises provided, is the hypothesis True, "
        f"False, or Unknown? Answer with only one word: "
        f'"True", "False", or "Unknown".\n\n'
        f"Answer:"
    )


def build_cot_prompt(context: str, question: str) -> str:
    """Build a CoT prompt for deeper reasoning evaluation."""
    hypothesis = question
    prefix = "Based on the above information, is the following statement true, false, or uncertain?"
    if prefix in question:
        hypothesis = question.split(prefix)[-1].strip().rstrip(".")

    return (
        f"Based only on the given premises, determine if the hypothesis is "
        f"True, False, or Unknown.\n\n"
        f"Premises: {context}\n\n"
        f"Hypothesis: {hypothesis}\n\n"
        f"Let's think step by step. After your reasoning, state your final "
        f'answer as exactly one word: "True", "False", or "Unknown".\n\n'
        f"Reasoning:"
    )


# --- Answer Parsing ---

def parse_answer(response: str) -> str:
    """Parse model response to extract True/False/Unknown."""
    text = response.strip().lower()
    words = text.split()

    # Check last word first
    if words:
        last = words[-1].strip(".,!?;\"'")
        if last in ("true", "false", "unknown", "uncertain"):
            return "Unknown" if last == "uncertain" else last.capitalize()

    # Pattern matching
    if "answer is true" in text or "statement is true" in text:
        return "True"
    if "answer is false" in text or "statement is false" in text:
        return "False"
    if "answer is unknown" in text or "cannot determine" in text or "uncertain" in text:
        return "Unknown"

    # Last occurrence
    positions = {
        "True": text.rfind("true"),
        "False": text.rfind("false"),
        "Unknown": max(text.rfind("unknown"), text.rfind("uncertain")),
    }
    best = max(positions, key=positions.get)
    if positions[best] >= 0:
        return best

    return "Unknown"


# --- API Client ---

def query_model(prompt: str, base_url: str, temperature: float = 0,
                max_tokens: int = 512, use_skip_think: bool = True,
                max_retries: int = 3, timeout: int = 600) -> str:
    """Query llama-server completion endpoint with retry on timeout."""
    for attempt in range(1, max_retries + 1):
        try:
            if use_skip_think:
                payload = {
                    "prompt": (
                        f"<|im_start|>user\n{prompt}<|im_end|>\n"
                        f"<|im_start|>assistant\n<think>\n</think>\n"
                    ),
                    "n_predict": max_tokens,
                    "temperature": temperature,
                    "stop": ["<|im_end|>"],
                }
                resp = requests.post(f"{base_url}/completion",
                                     json=payload, timeout=timeout)
                resp.raise_for_status()
                return resp.json().get("content", "")
            else:
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                resp = requests.post(f"{base_url}/v1/chat/completions",
                                     json=payload, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                msg = data["choices"][0]["message"]
                return msg.get("content", "") or msg.get("reasoning_content", "")
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                print(f"\n  Timeout (attempt {attempt}/{max_retries}), retrying...")
                time.sleep(2)
            else:
                raise


# --- Complexity Binning ---

def get_complexity_bin(complexity: float) -> int:
    """Assign a complexity value to one of 9 bins (0-8)."""
    bin_width = (NSALR_CMAX - NSALR_CMIN) / NUM_BINS
    b = int((complexity - NSALR_CMIN) / bin_width)
    return max(0, min(b, NUM_BINS - 1))


# --- Dataset Loading ---

ANSWER_MAP = {"A": "True", "B": "False", "C": "Unknown"}


def load_dataset(name: str) -> list:
    """Load and normalize a dataset."""
    path = DATASETS[name]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = []
    for item in data:
        label = ANSWER_MAP.get(item.get("answer", ""), "Unknown")
        entry = {
            "id": item.get("id", len(items)),
            "context": item.get("context", ""),
            "question": item.get("question", ""),
            "label": label,
            "dataset": name,
        }
        # NSA-LR has pre-computed complexity
        if "complexity" in item:
            entry["complexity"] = item["complexity"]
            entry["bin"] = get_complexity_bin(item["complexity"])
        else:
            # ProverQA: assign bin by difficulty level
            if "easy" in name:
                entry["complexity"] = 3.0
                entry["bin"] = 1
            elif "medium" in name:
                entry["complexity"] = 6.0
                entry["bin"] = 4
            else:
                entry["complexity"] = 10.0
                entry["bin"] = 7

        items.append(entry)
    return items


# --- Evaluation ---

def evaluate_dataset(name: str, base_url: str, tag: str,
                     use_cot: bool = False, limit: int = 0,
                     resume: bool = True,
                     skip_think: bool = True,
                     max_tokens: int = 512) -> dict:
    """Run evaluation on a single dataset."""
    items = load_dataset(name)
    if limit > 0:
        items = items[:limit]

    mode = "cot" if use_cot else "direct"
    out_dir = RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{name}_{mode}.jsonl"

    # Resume support
    processed_ids = set()
    if resume and out_file.exists():
        with open(out_file, "r") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        processed_ids.add(r["id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
        if processed_ids:
            print(f"  Resuming: {len(processed_ids)} already done")

    prompt_fn = build_cot_prompt if use_cot else build_prompt
    correct = 0
    total = 0
    results = []

    for item in tqdm(items, desc=f"{name} ({mode})", unit="q"):
        if item["id"] in processed_ids:
            continue

        prompt = prompt_fn(item["context"], item["question"])
        try:
            response = query_model(prompt, base_url,
                                   use_skip_think=skip_think,
                                   max_tokens=max_tokens)
        except Exception as e:
            print(f"\n  Error on {item['id']}: {e}")
            response = ""

        prediction = parse_answer(response)
        is_correct = prediction == item["label"]
        if is_correct:
            correct += 1
        total += 1

        result = {
            "id": item["id"],
            "dataset": name,
            "prediction": prediction,
            "label": item["label"],
            "correct": is_correct,
            "complexity": item.get("complexity", 0),
            "bin": item.get("bin", -1),
        }
        results.append(result)

        # Append to file
        with open(out_file, "a") as f:
            f.write(json.dumps(result) + "\n")

    accuracy = correct / total if total > 0 else 0
    return {
        "dataset": name,
        "mode": mode,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "results": results,
    }


# --- Comparison ---

def load_results(result_dir: Path) -> list:
    """Load all results from a result directory."""
    all_results = []
    for f in sorted(result_dir.glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    try:
                        all_results.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return all_results


def compute_bin_accuracy(results: list) -> dict:
    """Compute accuracy per complexity bin."""
    bins = {}
    for r in results:
        b = r.get("bin", -1)
        if b not in bins:
            bins[b] = {"correct": 0, "total": 0}
        bins[b]["total"] += 1
        if r.get("correct"):
            bins[b]["correct"] += 1

    for b in bins:
        bins[b]["accuracy"] = (
            bins[b]["correct"] / bins[b]["total"] if bins[b]["total"] > 0 else 0
        )
    return bins


def compare_results(dir_a: Path, dir_b: Path):
    """Compare two result directories and print analysis."""
    results_a = load_results(dir_a)
    results_b = load_results(dir_b)

    tag_a = dir_a.name
    tag_b = dir_b.name

    print(f"\n{'='*70}")
    print(f"  LPT Benchmark Comparison: {tag_a} vs {tag_b}")
    print(f"{'='*70}")

    # Overall accuracy by dataset
    datasets_a = {}
    datasets_b = {}
    for r in results_a:
        ds = r["dataset"]
        if ds not in datasets_a:
            datasets_a[ds] = {"correct": 0, "total": 0}
        datasets_a[ds]["total"] += 1
        if r["correct"]:
            datasets_a[ds]["correct"] += 1

    for r in results_b:
        ds = r["dataset"]
        if ds not in datasets_b:
            datasets_b[ds] = {"correct": 0, "total": 0}
        datasets_b[ds]["total"] += 1
        if r["correct"]:
            datasets_b[ds]["correct"] += 1

    print(f"\n{'Dataset':<20} {'N':>5} {'':>3} {tag_a:>10} {tag_b:>10} {'Delta':>8}")
    print("-" * 60)
    all_datasets = sorted(set(list(datasets_a.keys()) + list(datasets_b.keys())))
    for ds in all_datasets:
        a = datasets_a.get(ds, {"correct": 0, "total": 0})
        b = datasets_b.get(ds, {"correct": 0, "total": 0})
        n = max(a["total"], b["total"])
        acc_a = a["correct"] / a["total"] * 100 if a["total"] else 0
        acc_b = b["correct"] / b["total"] * 100 if b["total"] else 0
        delta = acc_b - acc_a
        sign = "+" if delta > 0 else ""
        print(f"{ds:<20} {n:>5}   {acc_a:>9.1f}% {acc_b:>9.1f}% {sign}{delta:>6.1f}%")

    # Overall
    total_a = sum(d["correct"] for d in datasets_a.values())
    total_n_a = sum(d["total"] for d in datasets_a.values())
    total_b = sum(d["correct"] for d in datasets_b.values())
    total_n_b = sum(d["total"] for d in datasets_b.values())
    oa = total_a / total_n_a * 100 if total_n_a else 0
    ob = total_b / total_n_b * 100 if total_n_b else 0
    print("-" * 60)
    print(f"{'TOTAL':<20} {max(total_n_a,total_n_b):>5}   {oa:>9.1f}% {ob:>9.1f}% {'+' if ob>oa else ''}{ob-oa:>6.1f}%")

    # Complexity bin breakdown (NSA-LR only)
    nsalr_a = [r for r in results_a if r["dataset"] == "nsalr"]
    nsalr_b = [r for r in results_b if r["dataset"] == "nsalr"]

    if nsalr_a and nsalr_b:
        bins_a = compute_bin_accuracy(nsalr_a)
        bins_b = compute_bin_accuracy(nsalr_b)

        print(f"\n  NSA-LR Complexity Bin Breakdown (LoCM)")
        bin_width = (NSALR_CMAX - NSALR_CMIN) / NUM_BINS
        print(f"  {'Bin':>3} {'LoCM Range':>14} {'N':>5} {tag_a:>10} {tag_b:>10} {'Delta':>8}")
        print("  " + "-" * 55)
        for b in range(NUM_BINS):
            lo = NSALR_CMIN + b * bin_width
            hi = lo + bin_width
            ba = bins_a.get(b, {"accuracy": 0, "total": 0})
            bb = bins_b.get(b, {"accuracy": 0, "total": 0})
            n = max(ba["total"], bb["total"])
            aa = ba["accuracy"] * 100
            ab = bb["accuracy"] * 100
            delta = ab - aa
            sign = "+" if delta > 0 else ""
            print(f"  {b+1:>3} {lo:>5.1f}-{hi:>5.1f}   {n:>5} {aa:>9.1f}% {ab:>9.1f}% {sign}{delta:>6.1f}%")

    # Save comparison report
    report = {
        "tag_a": tag_a, "tag_b": tag_b,
        "datasets": {ds: {
            "accuracy_a": datasets_a.get(ds, {}).get("correct", 0) / max(datasets_a.get(ds, {}).get("total", 1), 1),
            "accuracy_b": datasets_b.get(ds, {}).get("correct", 0) / max(datasets_b.get(ds, {}).get("total", 1), 1),
        } for ds in all_datasets},
        "overall_accuracy_a": oa, "overall_accuracy_b": ob,
    }
    report_path = RESULTS_DIR / f"comparison_{tag_a}_vs_{tag_b}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved: {report_path}")


# --- Main ---

def main():
    parser = argparse.ArgumentParser(description="LPT Benchmark Evaluation")
    parser.add_argument("--tag", type=str, default="test",
                        help="Tag for this run (e.g., 'baseline', 'lora')")
    parser.add_argument("--port", type=int, default=8090,
                        help="llama-server port")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--datasets", nargs="+",
                        choices=list(DATASETS.keys()) + ["all", "proverqa", "nsalr"],
                        default=["all"])
    parser.add_argument("--cot", action="store_true",
                        help="Use Chain-of-Thought prompting")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit items per dataset (0=all)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Don't resume from previous results")
    parser.add_argument("--thinking", action="store_true",
                        help="Allow model to think (don't skip-think). "
                             "Uses /v1/chat/completions with full token budget.")
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="Max tokens for generation (default: 512 for direct, "
                             "4096 for --thinking)")
    parser.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"),
                        help="Compare two result directories")
    args = parser.parse_args()

    if args.compare:
        compare_results(Path(args.compare[0]), Path(args.compare[1]))
        return

    base_url = f"http://{args.host}:{args.port}"

    # Check server health
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        if r.json().get("status") != "ok":
            print(f"Server not ready: {r.json()}")
            sys.exit(1)
    except Exception as e:
        print(f"Cannot connect to server at {base_url}: {e}")
        sys.exit(1)

    # Resolve dataset selection
    if "all" in args.datasets:
        ds_names = list(DATASETS.keys())
    elif "proverqa" in args.datasets:
        ds_names = [k for k in DATASETS if k.startswith("proverqa")]
    elif "nsalr" in args.datasets:
        ds_names = ["nsalr"]
    else:
        ds_names = args.datasets

    skip_think = not args.thinking
    if args.max_tokens > 0:
        max_tokens = args.max_tokens
    else:
        max_tokens = 4096 if args.thinking else 512

    think_label = "Thinking" if args.thinking else "Skip-think"
    print(f"LPT Evaluation | tag={args.tag} | server={base_url}")
    print(f"Datasets: {', '.join(ds_names)}")
    print(f"Mode: {'CoT' if args.cot else 'Direct'} | {think_label} | max_tokens={max_tokens}")
    if args.limit:
        print(f"Limit: {args.limit} per dataset")
    print()

    summaries = []
    for name in ds_names:
        result = evaluate_dataset(
            name, base_url, args.tag,
            use_cot=args.cot, limit=args.limit,
            resume=not args.no_resume,
            skip_think=skip_think,
            max_tokens=max_tokens,
        )
        summaries.append(result)
        print(f"  {name}: {result['accuracy']*100:.1f}% ({result['correct']}/{result['total']})")

    # Save summary
    out_dir = RESULTS_DIR / args.tag
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump([{k: v for k, v in s.items() if k != "results"} for s in summaries],
                  f, indent=2)

    total_correct = sum(s["correct"] for s in summaries)
    total_n = sum(s["total"] for s in summaries)
    print(f"\nOverall: {total_correct/total_n*100:.1f}% ({total_correct}/{total_n})")
    print(f"Results saved: {out_dir}/")


if __name__ == "__main__":
    main()
