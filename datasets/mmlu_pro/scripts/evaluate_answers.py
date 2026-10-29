#!/usr/bin/env python3
"""
MMLU-Pro Answer Evaluation Script for Laya Router.
Extracts predicted multiple-choice choices (A-J), compares against canonical gold keys,
and produces binary supervision labels (1/0/null) with per-category accuracy breakdowns.

Usage:
    python datasets/mmlu_pro/scripts/evaluate_answers.py --input-file data/mmlu_pro/mmlu_pro_validation_answers.jsonl
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
import sys
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from typing import Any, Dict

# Ensure local script directory and repo root are accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from utils import (
    append_jsonl_record,
    evaluate_mmlu_pro_record,
    load_processed_ids,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mmlu_pro_evaluate")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers against gold MMLU-Pro answers."
    )
    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        help="Input JSONL file containing generated answers",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output JSONL file for evaluated records (default: replaces '_answers.jsonl' with '_evaluated.jsonl')",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume evaluation by skipping existing example_ids in output file (default: True)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    input_file = args.input_file
    if not os.path.exists(input_file):
        logger.error("Input file not found: %s", input_file)
        sys.exit(1)

    output_file = args.output_file
    if not output_file:
        if input_file.endswith("_answers.jsonl"):
            output_file = input_file.replace("_answers.jsonl", "_evaluated.jsonl")
        else:
            base, ext = os.path.splitext(input_file)
            output_file = f"{base}_evaluated{ext}"

    logger.info("Evaluating answers from: %s", input_file)
    logger.info("Saving evaluation results to: %s", output_file)

    processed_ids = set()
    if not args.resume and os.path.exists(output_file):
        logger.info("Fresh run requested (--no-resume). Truncating existing output file: %s", output_file)
        open(output_file, "w", encoding="utf-8").close()
    elif args.resume and os.path.exists(output_file):
        processed_ids = load_processed_ids(output_file)
        logger.info("Resume mode active. Found %d already-evaluated records in '%s'.", len(processed_ids), output_file)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    run_stats = {
        "total_in_input": 0,
        "skipped_resumed": 0,
        "evaluated_now": 0,
    }

    with open(input_file, "r", encoding="utf-8") as f_in:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            run_stats["total_in_input"] += 1
            try:
                raw_rec = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Corrupt JSON line in input file: %s", e)
                continue

            eid = raw_rec.get("example_id")
            if args.resume and eid in processed_ids:
                run_stats["skipped_resumed"] += 1
                continue

            eval_rec = evaluate_mmlu_pro_record(raw_rec)
            eval_rec["evaluated_at"] = datetime.now(timezone.utc).isoformat()
            append_jsonl_record(output_file, eval_rec)
            if eid:
                processed_ids.add(eid)
            run_stats["evaluated_now"] += 1

    # Read complete output file for dataset-level statistics
    overall_stats = {
        "total_records": 0,
        "correct": 0,
        "incorrect": 0,
        "parse_failed": 0,
        "generation_failed": 0,
        "gold_missing": 0,
        "requires_manual_review": 0,
        "extraction_methods": {},
        "per_category": {},
    }

    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f_out:
            for line in f_out:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                overall_stats["total_records"] += 1
                st = rec.get("evaluation_status", "unknown")
                overall_stats[st] = overall_stats.get(st, 0) + 1

                if rec.get("requires_manual_review"):
                    overall_stats["requires_manual_review"] += 1

                meth = rec.get("extraction_method", "unknown")
                overall_stats["extraction_methods"][meth] = (
                    overall_stats["extraction_methods"].get(meth, 0) + 1
                )

                cat = rec.get("category", "unknown")
                if cat not in overall_stats["per_category"]:
                    overall_stats["per_category"][cat] = {"total": 0, "correct": 0, "incorrect": 0, "parse_failed": 0}
                overall_stats["per_category"][cat]["total"] += 1
                if st == "correct":
                    overall_stats["per_category"][cat]["correct"] += 1
                elif st == "incorrect":
                    overall_stats["per_category"][cat]["incorrect"] += 1
                elif st == "parse_failed":
                    overall_stats["per_category"][cat]["parse_failed"] += 1

    print("\n" + "=" * 70)
    print("MMLU-PRO EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total records in input:     {run_stats['total_in_input']}")
    print(f"Already evaluated (skipped):{run_stats['skipped_resumed']}")
    print(f"Evaluated this run:         {run_stats['evaluated_now']}")
    print(f"Total records in output:    {overall_stats['total_records']}")
    print("-" * 70)
    print(f"Correct answers (label=1):  {overall_stats['correct']}")
    print(f"Incorrect answers (label=0):{overall_stats['incorrect']}")
    print(f"Parse failures (label=None):{overall_stats.get('parse_failed', 0)}")
    print(f"Gen failures (label=None):  {overall_stats.get('generation_failed', 0)}")
    print(f"Gold missing (label=None):  {overall_stats.get('gold_missing', 0)}")
    print(f"Flagged for manual review:  {overall_stats['requires_manual_review']}")
    print("-" * 70)

    evaluated_valid = overall_stats["correct"] + overall_stats["incorrect"]
    if evaluated_valid > 0:
        accuracy = (overall_stats["correct"] / evaluated_valid) * 100
        print(f"Accuracy (on valid parses): {accuracy:.2f}% ({overall_stats['correct']}/{evaluated_valid})")
    if overall_stats["total_records"] > 0:
        overall_acc = (overall_stats["correct"] / overall_stats["total_records"]) * 100
        print(f"Accuracy (strict / total):  {overall_acc:.2f}% ({overall_stats['correct']}/{overall_stats['total_records']})")

    print("-" * 70)
    print("Extraction methods breakdown:")
    for method, count in overall_stats["extraction_methods"].items():
        print(f"  - {method}: {count}")

    if overall_stats["per_category"]:
        print("-" * 70)
        print("Per-category performance breakdown:")
        for cat, stats in sorted(overall_stats["per_category"].items()):
            valid_cat = stats["correct"] + stats["incorrect"]
            cat_acc = (stats["correct"] / valid_cat * 100) if valid_cat > 0 else 0.0
            print(f"  - {cat:<20}: {cat_acc:5.1f}% ({stats['correct']}/{stats['total']}) [failed parses: {stats['parse_failed']}]")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
