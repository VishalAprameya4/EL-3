"""
Phase 3 — Full Pipeline Runner
Runs all three steps in sequence for a given split:
  1. prepare_dataset  → build prompts JSONL
  2. generate_answers → run weak model
  3. generate_answers → run strong model
  4. evaluate_answers → build routing_labels CSV

Usage:
    python datasets/finqa/scripts/run_pipeline.py \
        --split train \
        --max_items 500      # for a quick pilot run; omit for full split

Requires: Ollama running with qwen2.5:1.5b and qwen2.5:7b pulled.
"""

import argparse
import subprocess
import sys
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(BASE, "scripts")
RESULTS = os.path.join(BASE, "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(BASE)), "Datasets", "FinQA", "dataset")


def run(cmd: list[str]):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--max_items", type=int, default=None,
                        help="Cap items for pilot. Omit for full split.")
    parser.add_argument("--skip_weak",   action="store_true")
    parser.add_argument("--skip_strong", action="store_true")
    parser.add_argument("--resume",      action="store_true",
                        help="Resume interrupted inference")
    args = parser.parse_args()

    python = sys.executable
    split  = args.split

    # Step 1 — build prompts
    cmd = [python, os.path.join(SCRIPTS, "prepare_dataset.py"),
           "--data_dir", DATA_DIR,
           "--out_dir",  RESULTS,
           "--split",    split]
    if args.max_items:
        cmd += ["--max_items", str(args.max_items)]
    run(cmd)

    prompts_path = os.path.join(RESULTS, f"{split}_prompts.jsonl")

    # Step 2 — weak model inference
    if not args.skip_weak:
        cmd = [python, os.path.join(SCRIPTS, "generate_answers.py"),
               "--prompts", prompts_path,
               "--model",   "weak",
               "--out_dir", RESULTS]
        if args.resume:
            cmd.append("--resume")
        run(cmd)

    # Step 3 — strong model inference
    if not args.skip_strong:
        cmd = [python, os.path.join(SCRIPTS, "generate_answers.py"),
               "--prompts", prompts_path,
               "--model",   "strong",
               "--out_dir", RESULTS]
        if args.resume:
            cmd.append("--resume")
        run(cmd)

    # Step 4 — evaluate & generate routing labels
    run([python, os.path.join(SCRIPTS, "evaluate_answers.py"),
         "--weak_raw",   os.path.join(RESULTS, f"{split}_weak_raw.jsonl"),
         "--strong_raw", os.path.join(RESULTS, f"{split}_strong_raw.jsonl"),
         "--out_dir",    RESULTS,
         "--split",      split])

    print(f"\n✅ Pipeline complete for split={split}")
    print(f"   Labels at: {RESULTS}/{split}_routing_labels.csv")


if __name__ == "__main__":
    main()
