#!/usr/bin/env python3
"""Build phased curriculum datasets for SGR Logical Curriculum Learning (LCL).

Converts curriculum data (<graph> format) and original SFT data (triple format)
into a unified format, then splits by LoCM phase for staged training.

Phase 1 (LoCM < 6):   Foundation — basic graph structure, 1-2 hop
Phase 2 (LoCM 6-10):  Stabilization — multi-condition, 3-4 hop
Phase 3 (LoCM 10-15): Transition — approaching phase boundary
Phase 4 (LoCM 15-30): Challenge — complex multi-hop (exclude LoCM > 30 outliers)

Usage:
    python data/build_curriculum_dataset.py [--curriculum-dir PATH] [--output-dir PATH]
"""

import argparse
import csv
import json
import os
import re
from typing import List, Tuple


# ── LoCM estimation ────────────────────────────────────────────────────────────

def locm_estimate_original(question: str, optimal_reasoning: str) -> float:
    """Estimate LoCM for original SFT data (triple format)."""
    parts = re.split(r"(?<=[.!?])\s+", question.strip())
    premises = max(1, len(parts) - 1)

    lines = [l.strip() for l in optimal_reasoning.strip().split("\n") if l.strip()]
    hops = max(1, len(lines))

    op_weights = {
        r"\bonly if\b": 1.5,
        r"\bif and only if\b": 2.0,
        r"\bif\b": 0.8,
        r"\band\b": 0.5,
        r"\bor\b": 0.7,
        r"\bnot\b": 0.3,
    }
    op_score = 0.0
    for pattern, weight in op_weights.items():
        op_score += len(re.findall(pattern, question, re.IGNORECASE)) * weight

    return round((premises * 0.7) + (hops * 0.9) + op_score, 2)


# ── Graph-to-triple conversion ─────────────────────────────────────────────────

def graph_to_triples(graph_json: dict) -> List[List[str]]:
    """Convert <graph> JSON (nodes + edges) to list of triple steps.

    Each edge [src_id, dst_id] becomes:
        ["src content", "leads to", "dst content"]
    Nodes without incoming edges are listed first as premise triples.
    """
    node_map = {n["id"]: n["content"] for n in graph_json["nodes"]}
    dst_ids = {e[1] for e in graph_json["edges"]}

    triples = []

    # Premise nodes (no incoming edges) — add as self-referencing steps
    for node in graph_json["nodes"]:
        if node["id"] not in dst_ids and not node.get("dependencies"):
            triples.append([node["content"], "is premise", node["content"]])

    # Edge-based triples
    for src_id, dst_id in graph_json["edges"]:
        src_content = node_map.get(src_id, src_id)
        dst_content = node_map.get(dst_id, dst_id)
        triples.append([src_content, "leads to", dst_content])

    return triples


def parse_curriculum_row(row: dict) -> dict:
    """Convert a curriculum CSV row (<graph> format) to original SFT format."""
    opt = row["Optimal Reasoning"]

    # Extract graph JSON
    graph_match = re.search(r"<graph>(.*?)</graph>", opt)
    if not graph_match:
        return None
    graph_json = json.loads(graph_match.group(1))

    # Extract answer
    answer_match = re.search(r"<answer>(.*?)</answer>", opt)
    answer = answer_match.group(1) if answer_match else ""

    # Convert graph to triples
    triples = graph_to_triples(graph_json)

    # Format as original Optimal Reasoning (one triple per line)
    opt_reasoning_lines = [json.dumps(t, ensure_ascii=False) for t in triples]
    opt_reasoning = "\n".join(opt_reasoning_lines)

    return {
        "Question": row["Question"],
        "Reasoning Path1": "",
        "Reasoning Path2": "",
        "Reasoning Path3": "",
        "Optimal Reasoning": opt_reasoning,
        "Pred": "",
        "Label": answer,
        "LoCM": float(row.get("LoCM", 0)),
        "Source": row.get("Source", "curriculum"),
        "Phase": row.get("Phase", ""),
    }


# ── Main build ─────────────────────────────────────────────────────────────────

PHASE_BOUNDS = [
    ("phase1", 0, 6),
    ("phase2", 6, 10),
    ("phase3", 10, 15),
    ("phase4", 15, 30),
]

FIELDNAMES = [
    "Question",
    "Reasoning Path1",
    "Reasoning Path2",
    "Reasoning Path3",
    "Optimal Reasoning",
    "Pred",
    "Label",
    "LoCM",
    "Source",
    "Phase",
]


def load_curriculum_rows(curriculum_dir: str) -> List[dict]:
    """Load and convert curriculum CSV files."""
    csv_path = os.path.join(curriculum_dir, "public_phase1_phase2_all.csv")
    if not os.path.exists(csv_path):
        print(f"[WARN] Curriculum file not found: {csv_path}")
        return []

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            converted = parse_curriculum_row(raw)
            if converted:
                rows.append(converted)

    print(f"[curriculum] Loaded {len(rows)} rows from {csv_path}")
    return rows


def load_original_rows(original_csv: str) -> List[dict]:
    """Load original SFT data and tag with LoCM."""
    rows = []
    with open(original_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            q = raw.get("Question", "")
            opt = raw.get("Optimal Reasoning", "")
            if not q or not opt:
                continue

            locm = locm_estimate_original(q, opt)
            row = dict(raw)
            row["LoCM"] = locm
            row["Source"] = "original_sft"
            row["Phase"] = ""
            rows.append(row)

    print(f"[original] Loaded {len(rows)} rows from {original_csv}")
    return rows


def assign_phase(locm: float) -> str:
    """Assign phase label based on LoCM value."""
    for phase_name, lo, hi in PHASE_BOUNDS:
        if lo <= locm < hi:
            return phase_name
    return ""  # LoCM >= 30, excluded


def write_phase_csv(output_dir: str, phase_name: str, rows: List[dict]):
    """Write a single phase CSV."""
    path = os.path.join(output_dir, f"{phase_name}.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  {phase_name}: {len(rows)} rows -> {path}")


def build(curriculum_dir: str, original_csv: str, output_dir: str):
    """Build all phase datasets."""
    os.makedirs(output_dir, exist_ok=True)

    # Load both sources
    curriculum_rows = load_curriculum_rows(curriculum_dir)
    original_rows = load_original_rows(original_csv)

    # Merge and assign phases
    all_rows = curriculum_rows + original_rows
    phase_buckets = {name: [] for name, _, _ in PHASE_BOUNDS}
    excluded = 0

    for row in all_rows:
        locm = float(row["LoCM"])
        phase = assign_phase(locm)
        if phase:
            row["Phase"] = phase
            phase_buckets[phase].append(row)
        else:
            excluded += 1

    # Sort each phase by LoCM
    for phase_name in phase_buckets:
        phase_buckets[phase_name].sort(key=lambda r: float(r["LoCM"]))

    # Report
    print(f"\n{'='*60}")
    print(f"Phase distribution (excluded LoCM >= 30: {excluded})")
    print(f"{'='*60}")
    total = 0
    for phase_name, _, _ in PHASE_BOUNDS:
        rows = phase_buckets[phase_name]
        total += len(rows)
        sources = {}
        for r in rows:
            src = r["Source"].split(":")[0] if ":" in r["Source"] else r["Source"]
            sources[src] = sources.get(src, 0) + 1
        src_str = ", ".join(f"{k}={v}" for k, v in sorted(sources.items()))
        locm_vals = [float(r["LoCM"]) for r in rows]
        if locm_vals:
            print(
                f"  {phase_name}: {len(rows):>5} rows  "
                f"LoCM {min(locm_vals):.1f}-{max(locm_vals):.1f}  "
                f"({src_str})"
            )
        else:
            print(f"  {phase_name}: {len(rows):>5} rows  (empty)")
    print(f"  TOTAL:  {total:>5} rows")
    print()

    # Write phase CSVs
    for phase_name, _, _ in PHASE_BOUNDS:
        write_phase_csv(output_dir, phase_name, phase_buckets[phase_name])

    # Write combined all-phases CSV (for reference)
    combined = []
    for phase_name, _, _ in PHASE_BOUNDS:
        combined.extend(phase_buckets[phase_name])
    write_phase_csv(output_dir, "all_phases", combined)

    # Write manifest
    manifest = {
        "phases": {},
        "excluded_locm_gte_30": excluded,
        "total": total,
    }
    for phase_name, lo, hi in PHASE_BOUNDS:
        rows = phase_buckets[phase_name]
        manifest["phases"][phase_name] = {
            "count": len(rows),
            "locm_range": [lo, hi],
            "file": f"{phase_name}.csv",
        }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  manifest -> {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Build phased curriculum datasets for SGR LCL")
    parser.add_argument(
        "--curriculum-dir",
        default=os.path.expanduser(
            "~/Documents/second_brain/COG-vault/03-professional/sgr-dev/datasets/curriculum_phases"
        ),
        help="Directory containing public_phase1_phase2_all.csv",
    )
    parser.add_argument(
        "--original-csv",
        default=None,
        help="Path to original graph_reasoning_data.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for phase CSVs",
    )
    args = parser.parse_args()

    # Resolve paths relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)

    if args.original_csv is None:
        args.original_csv = os.path.join(
            repo_root, "data", "datasets", "training_data", "graph_reasoning_data.csv"
        )
    if args.output_dir is None:
        args.output_dir = os.path.join(repo_root, "data", "datasets", "curriculum")

    build(args.curriculum_dir, args.original_csv, args.output_dir)


if __name__ == "__main__":
    main()
