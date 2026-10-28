#!/usr/bin/env python3
"""
Orchestration pipeline for GSM8K answer generation and evaluation for Laya Router.

Usage:
    # Run the 20-example pilot and show detailed audit:
    python scripts/gsm8k/run_pipeline.py --pilot

    # Resume full generation on GSM8K train split:
    python scripts/gsm8k/run_pipeline.py --full --yes

    # Audit an existing evaluated file:
    python scripts/gsm8k/run_pipeline.py --audit --eval-file data/gsm8k/pilot_evaluated.jsonl
"""

import argparse
import json
import logging
import os
import subprocess
import sys

# Ensure scripts module is accessible
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.gsm8k.utils import (
    DEFAULT_OLLAMA_URL,
    TARGET_MODEL,
    check_ollama_status,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("gsm8k_pipeline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run GSM8K answer generation and evaluation pipeline for Laya Router."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pilot",
        action="store_true",
        help="Run 20-example pilot generation, evaluation, and auditing",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Run full GSM8K training set generation (7,473 examples)",
    )
    group.add_argument(
        "--audit",
        action="store_true",
        help="Audit and display representative cases from evaluated file",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Custom example limit (defaults to 20 for --pilot, all for --full)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting index offset (default: 0)",
    )
    parser.add_argument(
        "--answers-file",
        type=str,
        default=None,
        help="Path to answers JSONL file",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default=None,
        help="Path to evaluated JSONL file",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of concurrent worker threads for generation (default: 2 for RTX 5060)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume generation/evaluation if output file exists (default: True)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm execution without interactive prompt (required for non-interactive --full)",
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Run only answer generation",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run only answer evaluation",
    )
    return parser.parse_args()


def run_command_stream(cmd, cwd=None):
    """Executes a command and streams output to terminal."""
    logger.info("Executing: %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in iter(proc.stdout.readline, ""):
        print(line, end="")
    proc.stdout.close()
    return_code = proc.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, cmd)


def audit_evaluated_file(filepath: str, max_samples_per_category: int = 3):
    """Inspects an evaluated file and prints representative correct, incorrect, and failure cases."""
    if not os.path.exists(filepath):
        logger.error("Audit target file not found: %s", filepath)
        return

    correct_samples = []
    incorrect_samples = []
    review_samples = []
    parse_failed_samples = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            status = rec.get("evaluation_status")
            if status == "correct" and len(correct_samples) < max_samples_per_category:
                correct_samples.append(rec)
            elif status == "incorrect" and len(incorrect_samples) < max_samples_per_category:
                incorrect_samples.append(rec)
            elif status == "parse_failed" and len(parse_failed_samples) < max_samples_per_category:
                parse_failed_samples.append(rec)

            if rec.get("requires_manual_review") and len(review_samples) < max_samples_per_category:
                review_samples.append(rec)

    print("\n" + "=" * 70)
    print(f"AUDIT REPORT FOR: {filepath}")
    print("=" * 70)

    def print_sample(rec, category_name):
        print(f"\n--- [{category_name}] ID: {rec.get('example_id')} ---")
        print(f"Question: {rec.get('question')[:140]}...")
        print(f"Extracted Gold:      {rec.get('extracted_gold_answer')} (Normalized: {rec.get('normalized_gold_answer')})")
        print(f"Extracted Predicted: {rec.get('extracted_predicted_answer')} (Normalized: {rec.get('normalized_predicted_answer')})")
        print(f"Extraction Method:   {rec.get('extraction_method')}")
        print(f"Evaluation Status:   {rec.get('evaluation_status')} | Label: {rec.get('correctness_label')}")
        resp = rec.get("raw_model_response") or ""
        snippet = resp.strip()[-200:].replace("\n", " ") if resp else "None"
        print(f"Model Ending Snippet: {snippet}")

    print("\n>>> REPRESENTATIVE CORRECT CASES (label = 1):")
    for s in correct_samples:
        print_sample(s, "CORRECT")

    print("\n>>> REPRESENTATIVE INCORRECT CASES (label = 0):")
    if incorrect_samples:
        for s in incorrect_samples:
            print_sample(s, "INCORRECT")
    else:
        print("  (No incorrect cases in this sample)")

    print("\n>>> REPRESENTATIVE PARSE FAILURE CASES (label = None):")
    if parse_failed_samples:
        for s in parse_failed_samples:
            print_sample(s, "PARSE FAILURE")
    else:
        print("  (None - 100% parse success in this sample)")

    print("\n>>> SAMPLES FLAGGED FOR MANUAL REVIEW:")
    if review_samples:
        for s in review_samples:
            print_sample(s, "MANUAL REVIEW REQUIRED")
    else:
        print("  (None flagged for manual review)")
    print("\n" + "=" * 70 + "\n")


def main():
    args = parse_args()
    py_exec = sys.executable

    # Preflight Ollama check
    is_ok, msg = check_ollama_status()
    if not is_ok:
        logger.error("Preflight Ollama check failed: %s", msg)
        sys.exit(1)
    logger.info("Preflight OK: %s", msg)

    if args.audit:
        if not args.eval_file:
            logger.error("--eval-file is required when using --audit.")
            sys.exit(1)
        audit_evaluated_file(args.eval_file)
        return

    # Set filepaths and limits
    if args.pilot:
        limit = args.limit or 20
        answers_file = args.answers_file or "data/gsm8k/pilot_answers.jsonl"
        eval_file = args.eval_file or "data/gsm8k/pilot_evaluated.jsonl"
    elif args.full:
        limit = args.limit  # None means all 7,473
        answers_file = args.answers_file or "data/gsm8k/gsm8k_train_answers.jsonl"
        eval_file = args.eval_file or "data/gsm8k/gsm8k_train_evaluated.jsonl"

        if not args.yes:
            print("\n" + "!" * 70)
            print("SAFETY WARNING: Full generation on GSM8K training set (7,473 examples)")
            print("Target Model: qwen2.5:1.5b")
            print("Estimated time: ~5.0 hours at ~2.5s per example.")
            print("To run in automated mode, pass --yes.")
            print("!" * 70)
            confirm = input("Are you sure you want to proceed with full run? [y/N]: ").strip().lower()
            if confirm not in ("y", "yes"):
                print("Aborted.")
                sys.exit(0)

    # 1. Answer Generation
    if not args.eval_only:
        gen_cmd = [
            py_exec,
            "scripts/gsm8k/generate_answers.py",
            "--output-file", answers_file,
            "--offset", str(args.offset),
            "--concurrency", str(args.concurrency),
        ]
        if limit is not None:
            gen_cmd.extend(["--limit", str(limit)])
        if args.resume:
            gen_cmd.append("--resume")
        else:
            gen_cmd.append("--no-resume")

        logger.info("Starting Answer Generation stage...")
        run_command_stream(gen_cmd)

    # 2. Answer Evaluation
    if not args.generate_only:
        eval_cmd = [
            py_exec,
            "scripts/gsm8k/evaluate_answers.py",
            "--input-file", answers_file,
            "--output-file", eval_file,
        ]
        if args.resume:
            eval_cmd.append("--resume")
        else:
            eval_cmd.append("--no-resume")

        logger.info("Starting Answer Evaluation stage...")
        run_command_stream(eval_cmd)

        # 3. Print Audit for Pilot runs
        if args.pilot:
            audit_evaluated_file(eval_file)


if __name__ == "__main__":
    main()
