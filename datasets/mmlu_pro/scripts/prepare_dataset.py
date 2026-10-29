#!/usr/bin/env python3
"""
MMLU-Pro Dataset Preparation Script for Laya Router.
Downloads the official Hugging Face dataset (TIGER-Lab/MMLU-Pro)
and standardizes official validation and test splits into canonical JSONL files.

Usage:
    python datasets/mmlu_pro/scripts/prepare_dataset.py
    python datasets/mmlu_pro/scripts/prepare_dataset.py --output-dir data/mmlu_pro --splits validation test
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any, Dict, List

from datasets import load_dataset

# Ensure local script directory and repo root are accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from utils import (
    CHOICE_LETTERS,
    format_question_prompt,
    parse_raw_options,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mmlu_pro_prepare")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare MMLU-Pro dataset splits into standardized JSONL files."
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="TIGER-Lab/MMLU-Pro",
        help="Hugging Face dataset repository (default: TIGER-Lab/MMLU-Pro)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/mmlu_pro",
        help="Output directory for prepared JSONL files (default: data/mmlu_pro)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["validation", "test"],
        help="Splits to prepare (default: validation test)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing prepared files if present",
    )
    return parser.parse_args()


def prepare_split(
    ds_split,
    split_name: str,
    output_path: str,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Standardizes one split and writes to a JSONL file with comprehensive validation.
    """
    if os.path.exists(output_path) and not overwrite:
        logger.info("File already exists: %s. Use --overwrite to regenerate.", output_path)
        with open(output_path, "r", encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
        return {
            "split": split_name,
            "count": count,
            "output_path": output_path,
            "status": "already_exists",
        }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    temp_path = f"{output_path}.tmp"

    seen_example_ids = set()
    category_counter = Counter()
    key_counter = Counter()
    opt_lens_counter = Counter()
    validation_issues = []
    written_count = 0

    with open(temp_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(ds_split):
            example_id = f"mmlu_pro_{split_name}_{idx:05d}"
            orig_qid = item.get("question_id")
            question = item.get("question", "")
            raw_options = item.get("options", [])
            raw_answer = str(item.get("answer", "")).strip().upper()
            answer_index = item.get("answer_index")
            category = item.get("category", "unknown")
            src = item.get("src", "")
            cot_content = item.get("cot_content", "")

            # Validation checks
            if not question.strip():
                validation_issues.append(f"Row {idx} (ID {orig_qid}): empty question text")
            if not isinstance(raw_options, list) or len(raw_options) < 2:
                validation_issues.append(f"Row {idx} (ID {orig_qid}): invalid options ({raw_options})")
            if not raw_answer or raw_answer not in CHOICE_LETTERS:
                validation_issues.append(f"Row {idx} (ID {orig_qid}): invalid answer '{raw_answer}'")
            if answer_index is not None and 0 <= answer_index < len(CHOICE_LETTERS):
                expected_letter = CHOICE_LETTERS[answer_index]
                if expected_letter != raw_answer:
                    validation_issues.append(
                        f"Row {idx} (ID {orig_qid}): answer '{raw_answer}' mismatches index {answer_index} ('{expected_letter}')"
                    )

            if example_id in seen_example_ids:
                validation_issues.append(f"Duplicate generated example_id: {example_id}")
            seen_example_ids.add(example_id)

            parsed_choices = parse_raw_options(raw_options)
            formatted_prompt = format_question_prompt(question, parsed_choices)

            record: Dict[str, Any] = {
                "example_id": example_id,
                "mmlu_pro_original_id": orig_qid,
                "index": idx,
                "split": split_name,
                "category": category,
                "src": src,
                "question": question,
                "choices": parsed_choices,
                "raw_options": raw_options,
                "canonical_gold_choice": raw_answer,
                "gold_answer": raw_answer,
                "answer_index": answer_index,
                "cot_content": cot_content,
                "formatted_prompt": formatted_prompt,
                "prepared_at": datetime.now(timezone.utc).isoformat(),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written_count += 1

            category_counter[category] += 1
            key_counter[raw_answer] += 1
            opt_lens_counter[len(parsed_choices)] += 1

    if validation_issues:
        logger.warning(
            "Found %d validation issues in split '%s'. First 5 issues:\n%s",
            len(validation_issues),
            split_name,
            "\n".join(f"  - {iss}" for iss in validation_issues[:5]),
        )

    # Atomic rename
    if os.path.exists(output_path):
        os.remove(output_path)
    os.rename(temp_path, output_path)

    return {
        "split": split_name,
        "count": written_count,
        "output_path": output_path,
        "key_distribution": dict(key_counter),
        "options_distribution": dict(opt_lens_counter),
        "category_distribution": dict(category_counter),
        "issues_count": len(validation_issues),
        "status": "prepared",
    }


def main():
    args = parse_args()
    logger.info("Loading MMLU-Pro dataset: %s...", args.dataset_name)

    try:
        ds_dict = load_dataset(args.dataset_name)
    except Exception as e:
        logger.error("Failed to load dataset '%s': %s", args.dataset_name, e)
        sys.exit(1)

    available_splits = list(ds_dict.keys())
    logger.info("Available splits in repository: %s", available_splits)

    print("\n" + "=" * 75)
    print("MMLU-PRO DATASET PREPARATION SUMMARY")
    print("=" * 75)

    for split in args.splits:
        if split not in ds_dict:
            logger.warning(
                "Requested split '%s' not present in dataset. Available: %s",
                split,
                available_splits,
            )
            continue

        out_file = os.path.join(args.output_dir, f"mmlu_pro_{split}.jsonl")
        logger.info("Preparing split '%s' (%d examples)...", split, len(ds_dict[split]))
        res = prepare_split(ds_dict[split], split, out_file, overwrite=args.overwrite)

        print(f"Split: {res['split'].upper()}")
        print(f"  - Examples: {res['count']}")
        print(f"  - Output: {res['output_path']}")
        print(f"  - Status: {res['status']}")
        if res.get("category_distribution"):
            print(f"  - Categories ({len(res['category_distribution'])}): {res['category_distribution']}")
            print(f"  - Gold Keys: {res['key_distribution']}")
            print(f"  - Options Distribution: {res['options_distribution']}")
            print(f"  - Validation Issues: {res.get('issues_count', 0)}")
        print("-" * 75)

    print("MMLU-Pro preparation complete.\n" + "=" * 75 + "\n")


if __name__ == "__main__":
    main()
