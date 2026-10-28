#!/usr/bin/env python3
"""
GSM8K Answer Evaluation Script for Laya Router.
Extracts predicted answers, normalizes numbers, compares with gold answers,
and produces binary supervision labels (1/0/null) with detailed statuses.

Usage:
    python datasets/gsm8k/scripts/evaluate_answers.py --input data/gsm8k/pilot_answers.jsonl --output data/gsm8k/pilot_evaluated.jsonl
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

# Ensure local script directory and repo root are accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from utils import (
    append_jsonl_record,
    compare_answers,
    extract_gold_answer,
    extract_predicted_answer,
    load_processed_ids,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("gsm8k_evaluate")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generated answers against gold GSM8K solutions."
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
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Numerical equivalence tolerance (default: 1e-6)",
    )
    return parser.parse_args()


def evaluate_record(record: Dict[str, Any], tolerance: float = 1e-6) -> Dict[str, Any]:
    """
    Evaluates a single generated record.
    Returns the enriched record with evaluation metadata.
    """
    eval_rec = dict(record)

    # Re-verify gold extraction if missing or needed
    gold_str = eval_rec.get("extracted_gold_answer")
    if gold_str is None and "raw_gold_answer" in eval_rec:
        gold_str, _ = extract_gold_answer(eval_rec["raw_gold_answer"])
        eval_rec["extracted_gold_answer"] = gold_str
    elif gold_str is None and "answer" in eval_rec:
        gold_str, _ = extract_gold_answer(eval_rec["answer"])
        eval_rec["extracted_gold_answer"] = gold_str

    gen_status = eval_rec.get("generation_status", "unknown")
    raw_response = eval_rec.get("raw_model_response")

    # If generation failed, do NOT falsely label as incorrect (0).
    # Correctness label must be None.
    if gen_status != "success" or not raw_response:
        eval_rec.update({
            "extracted_predicted_answer": None,
            "extraction_method": "generation_failed",
            "normalized_gold_answer": gold_str,
            "normalized_predicted_answer": None,
            "correctness_label": None,
            "evaluation_status": "generation_failed",
            "requires_manual_review": True,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        })
        return eval_rec

    # If gold answer itself could not be parsed
    if gold_str is None:
        eval_rec.update({
            "extracted_predicted_answer": None,
            "extraction_method": "gold_unparseable",
            "normalized_gold_answer": None,
            "normalized_predicted_answer": None,
            "correctness_label": None,
            "evaluation_status": "gold_unparseable",
            "requires_manual_review": True,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        })
        return eval_rec

    # Extract predicted answer using multi-strategy parser
    pred_str, method, is_ambiguous = extract_predicted_answer(raw_response)

    if pred_str is None:
        eval_rec.update({
            "extracted_predicted_answer": None,
            "extraction_method": method,
            "normalized_gold_answer": gold_str,
            "normalized_predicted_answer": None,
            "correctness_label": None,
            "evaluation_status": "parse_failed",
            "requires_manual_review": True,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        })
        return eval_rec

    # Compare extracted predicted answer with gold answer
    is_match, norm_gold, norm_pred = compare_answers(gold_str, pred_str, tolerance=tolerance)

    label = 1 if is_match else 0
    status = "correct" if is_match else "incorrect"

    eval_rec.update({
        "extracted_predicted_answer": pred_str,
        "extraction_method": method,
        "normalized_gold_answer": norm_gold,
        "normalized_predicted_answer": norm_pred,
        "correctness_label": label,
        "evaluation_status": status,
        "requires_manual_review": is_ambiguous,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    })
    return eval_rec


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

            eval_rec = evaluate_record(raw_rec, tolerance=args.tolerance)
            append_jsonl_record(output_file, eval_rec)
            if eid:
                processed_ids.add(eid)
            run_stats["evaluated_now"] += 1

    # Read the full output file to compute true overall summary statistics
    overall_stats = {
        "total_records": 0,
        "correct": 0,
        "incorrect": 0,
        "parse_failed": 0,
        "generation_failed": 0,
        "gold_unparseable": 0,
        "requires_manual_review": 0,
        "extraction_methods": {},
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

    # Print summary statistics
    print("\n" + "=" * 60)
    print("GSM8K EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total records in input:     {run_stats['total_in_input']}")
    print(f"Already evaluated (skipped):{run_stats['skipped_resumed']}")
    print(f"Evaluated this run:         {run_stats['evaluated_now']}")
    print(f"Total records in output:    {overall_stats['total_records']}")
    print("-" * 60)
    print(f"Correct answers (label=1):  {overall_stats['correct']}")
    print(f"Incorrect answers (label=0):{overall_stats['incorrect']}")
    print(f"Parse failures (label=None):{overall_stats.get('parse_failed', 0)}")
    print(f"Gen failures (label=None):  {overall_stats.get('generation_failed', 0)}")
    print(f"Flagged for manual review:  {overall_stats['requires_manual_review']}")
    print("-" * 60)

    evaluated_valid = overall_stats["correct"] + overall_stats["incorrect"]
    if evaluated_valid > 0:
        accuracy = (overall_stats["correct"] / evaluated_valid) * 100
        print(f"Accuracy (on valid parses): {accuracy:.2f}% ({overall_stats['correct']}/{evaluated_valid})")
    if overall_stats["total_records"] > 0:
        overall_acc = (overall_stats["correct"] / overall_stats["total_records"]) * 100
        print(f"Accuracy (strict / total):  {overall_acc:.2f}% ({overall_stats['correct']}/{overall_stats['total_records']})")

    print("-" * 60)
    print("Extraction methods breakdown:")
    for method, count in overall_stats["extraction_methods"].items():
        print(f"  - {method}: {count}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
