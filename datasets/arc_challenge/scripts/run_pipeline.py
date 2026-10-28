#!/usr/bin/env python3
"""
Orchestration pipeline for ARC-Challenge multiple-choice science questions for Laya Router.

Usage:
    # 1. Prepare and download dataset splits (train, validation, test):
    python datasets/arc_challenge/scripts/run_pipeline.py --prepare

    # 2. Run a 20-example pilot generation, evaluation, and audit on train:
    python datasets/arc_challenge/scripts/run_pipeline.py --pilot

    # 3. Audit an existing evaluated file:
    python datasets/arc_challenge/scripts/run_pipeline.py --audit --eval-file data/arc_challenge/arc_challenge_train_evaluated.jsonl

    # 4. Run full generation and evaluation on train split:
    python datasets/arc_challenge/scripts/run_pipeline.py --full --split train --yes --concurrency 2
"""

import argparse
import json
import logging
import os
import sys

# Ensure local script directory and repo root are accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from shared.pipeline_utils import run_command_stream
from utils import check_ollama_status

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("arc_pipeline")


def parse_args():
    default_dir = "data/arc_challenge" if os.path.exists("data/arc_challenge") else ("data/arc" if os.path.exists("data/arc") else "data/arc_challenge")
    parser = argparse.ArgumentParser(
        description="Run ARC-Challenge preparation, answer generation, and evaluation pipeline."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prepare",
        action="store_true",
        help="Download and standardize all ARC-Challenge splits (train, validation, test)",
    )
    group.add_argument(
        "--pilot",
        action="store_true",
        help="Run 20-example pilot generation and evaluation on the train split",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Run full generation and evaluation on specified split",
    )
    group.add_argument(
        "--audit",
        action="store_true",
        help="Audit representative samples from an evaluated JSONL file",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
        help="Dataset split to target for pilot or full generation (default: train)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=default_dir,
        help=f"Directory for ARC JSONL datasets (default: {default_dir})",
    )
    parser.add_argument(
        "--answers-file",
        type=str,
        default=None,
        help="Custom output path for generated answers JSONL file",
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        default=None,
        help="Custom output path for evaluated JSONL file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples to generate (default: 20 for pilot, all for full)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting index offset into split",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of concurrent worker threads for generation (default: 2)",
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
        help="Confirm execution without interactive prompt (required for --full)",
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


def audit_arc_file(filepath: str, max_samples: int = 3):
    """Prints representative correct, incorrect, and review-flagged cases from an ARC evaluation file."""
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
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            status = rec.get("evaluation_status")
            if rec.get("requires_manual_review") and len(review_samples) < max_samples:
                review_samples.append(rec)

            if status == "correct" and len(correct_samples) < max_samples:
                correct_samples.append(rec)
            elif status == "incorrect" and len(incorrect_samples) < max_samples:
                incorrect_samples.append(rec)
            elif status == "parse_failed" and len(parse_failed_samples) < max_samples:
                parse_failed_samples.append(rec)

    def print_sample(s: dict, cat: str):
        print("-" * 70)
        print(f"[{cat}] ID: {s.get('example_id')} ({s.get('original_id')})")
        print(f"Question:    {s.get('question', '')[:120]}...")
        choices_str = ", ".join(f"{c.get('label')}: {c.get('text')}" for c in s.get("choices", []))
        print(f"Choices:     {choices_str[:120]}...")
        print(f"Gold:        Canonical={s.get('canonical_gold_choice')} (Raw={s.get('raw_gold_choice')})")
        print(f"Prediction:  {s.get('extracted_predicted_choice')} via {s.get('extraction_method')}")
        print(f"Status:      Label={s.get('correctness_label')} ({s.get('evaluation_status')}) | Review={s.get('requires_manual_review')}")
        raw = s.get("raw_model_response") or ""
        last_lines = "\n".join(raw.strip().split("\n")[-3:])
        print(f"Model Ending:\n{last_lines}")

    print("\n" + "=" * 70)
    print(f"ARC-CHALLENGE AUDIT REPORT: {filepath}")
    print("=" * 70)

    print("\n>>> SAMPLES: CORRECT PREDICTIONS (label=1):")
    for s in correct_samples:
        print_sample(s, "CORRECT")

    print("\n>>> SAMPLES: INCORRECT PREDICTIONS (label=0):")
    for s in incorrect_samples:
        print_sample(s, "INCORRECT")

    print("\n>>> SAMPLES: PARSE FAILURES (label=None):")
    if parse_failed_samples:
        for s in parse_failed_samples:
            print_sample(s, "PARSE FAILURE")
    else:
        print("  (None in audit sample)")

    print("\n>>> SAMPLES FLAGGED FOR MANUAL REVIEW:")
    if review_samples:
        for s in review_samples:
            print_sample(s, "REVIEW REQUIRED")
    else:
        print("  (None flagged)")
    print("\n" + "=" * 70 + "\n")


def main():
    args = parse_args()
    py_exec = sys.executable

    # 1. Dataset Preparation mode
    if args.prepare:
        prep_cmd = [
            py_exec,
            "datasets/arc_challenge/scripts/prepare_dataset.py",
            "--output-dir", args.data_dir,
            "--splits", "train", "validation", "test",
        ]
        run_command_stream(prep_cmd)
        return

    # 2. Audit mode
    if args.audit:
        if not args.eval_file:
            logger.error("--eval-file is required when using --audit.")
            sys.exit(1)
        audit_arc_file(args.eval_file)
        return

    # 3. Generation / Evaluation modes (requires Ollama)
    is_ok, msg = check_ollama_status()
    if not is_ok:
        logger.error("Preflight Ollama check failed: %s", msg)
        sys.exit(1)
    logger.info("Preflight OK: %s", msg)

    split = args.split
    prep_input_file = os.path.join(args.data_dir, f"arc_challenge_{split}.jsonl")
    if not os.path.exists(prep_input_file):
        # Check fallback
        alt_input = os.path.join("data/arc", f"arc_challenge_{split}.jsonl")
        if os.path.exists(alt_input):
            prep_input_file = alt_input
        else:
            logger.error(
                "Prepared data file '%s' not found. Run 'python datasets/arc_challenge/scripts/run_pipeline.py --prepare' first.",
                prep_input_file,
            )
            sys.exit(1)

    if args.pilot:
        limit = args.limit or 20
        answers_file = args.answers_file or os.path.join(args.data_dir, "pilot_answers.jsonl")
        eval_file = args.eval_file or os.path.join(args.data_dir, "pilot_evaluated.jsonl")
    elif args.full:
        limit = args.limit
        answers_file = args.answers_file or os.path.join(args.data_dir, f"arc_challenge_{split}_answers.jsonl")
        eval_file = args.eval_file or os.path.join(args.data_dir, f"arc_challenge_{split}_evaluated.jsonl")

        if not args.yes:
            print("\n" + "!" * 70)
            print(f"SAFETY WARNING: Full generation on ARC-Challenge split '{split}'")
            print("Target Model: qwen2.5:1.5b")
            print("To run non-interactively, pass --yes.")
            print("!" * 70)
            confirm = input("Are you sure you want to proceed? [y/N]: ").strip().lower()
            if confirm not in ("y", "yes"):
                print("Aborted.")
                sys.exit(0)

    # Generation step
    if not args.eval_only:
        gen_cmd = [
            py_exec,
            "datasets/arc_challenge/scripts/generate_answers.py",
            "--input-file", prep_input_file,
            "--output-file", answers_file,
            "--split", split,
            "--concurrency", str(args.concurrency),
            "--offset", str(args.offset),
        ]
        if limit is not None:
            gen_cmd.extend(["--limit", str(limit)])
        if args.resume:
            gen_cmd.append("--resume")
        else:
            gen_cmd.append("--no-resume")

        run_command_stream(gen_cmd)

    # Evaluation step
    if not args.generate_only:
        eval_cmd = [
            py_exec,
            "datasets/arc_challenge/scripts/evaluate_answers.py",
            "--input-file", answers_file,
            "--output-file", eval_file,
        ]
        if args.resume:
            eval_cmd.append("--resume")
        else:
            eval_cmd.append("--no-resume")

        run_command_stream(eval_cmd)

        if args.pilot:
            audit_arc_file(eval_file)


if __name__ == "__main__":
    main()
