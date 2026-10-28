#!/usr/bin/env python3
"""
ARC-Challenge Dataset Preparation Script for Laya Router.
Downloads the official Hugging Face dataset (allenai/ai2_arc, config: ARC-Challenge)
and standardizes train, validation, and test splits into canonical JSONL files.

Usage:
    python scripts/arc/prepare_dataset.py
    python scripts/arc/prepare_dataset.py --splits train validation test
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any, Dict, List

from datasets import load_dataset

# Ensure scripts module is accessible
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.arc.utils import (
    canonicalize_choice_label,
    format_question_prompt,
    parse_raw_choices,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("arc_prepare")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare ARC-Challenge dataset splits into standardized JSONL files."
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="allenai/ai2_arc",
        help="Hugging Face dataset repository (default: allenai/ai2_arc)",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="ARC-Challenge",
        help="Dataset configuration (default: ARC-Challenge)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/arc",
        help="Output directory for prepared JSONL files (default: data/arc)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        help="Splits to prepare (default: train validation test)",
    )
    return parser.parse_args()


def prepare_split(
    ds_split,
    split_name: str,
    output_path: str,
) -> Dict[str, Any]:
    """
    Standardizes one split and writes to a JSONL file without leaking or modifying gold keys.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    records = []
    choice_dist = {}
    key_dist = {}

    with open(output_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(ds_split):
            example_id = f"arc_challenge_{split_name}_{idx:05d}"
            arc_id = item["id"]
            question = item["question"]
            raw_choices = item["choices"]
            raw_answer_key = item["answerKey"]

            parsed_choices = parse_raw_choices(raw_choices)
            canonical_gold = canonicalize_choice_label(raw_answer_key)
            formatted_prompt = format_question_prompt(question, parsed_choices)

            record: Dict[str, Any] = {
                "example_id": example_id,
                "arc_original_id": arc_id,
                "index": idx,
                "split": split_name,
                "question": question,
                "choices": parsed_choices,
                "raw_choices": raw_choices,
                "original_answer_key": raw_answer_key,
                "canonical_gold_choice": canonical_gold,
                "formatted_prompt": formatted_prompt,
                "prepared_at": datetime.now(timezone.utc).isoformat(),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)

            key_dist[canonical_gold] = key_dist.get(canonical_gold, 0) + 1
            num_ch = len(parsed_choices)
            choice_dist[num_ch] = choice_dist.get(num_ch, 0) + 1

    return {
        "split": split_name,
        "count": len(records),
        "output_path": output_path,
        "key_distribution": key_dist,
        "choice_count_distribution": choice_dist,
    }


def main():
    args = parse_args()
    logger.info("Loading ARC-Challenge dataset: %s (config: %s)...", args.dataset_name, args.config_name)

    try:
        ds_dict = load_dataset(args.dataset_name, args.config_name)
    except Exception as e:
        logger.error("Failed to load dataset %s: %s", args.dataset_name, e)
        sys.exit(1)

    print("\n" + "=" * 70)
    print("ARC-CHALLENGE DATASET PREPARATION SUMMARY")
    print("=" * 70)

    for split in args.splits:
        if split not in ds_dict:
            logger.warning("Split '%s' not found in dataset. Available: %s", split, list(ds_dict.keys()))
            continue

        out_file = os.path.join(args.output_dir, f"arc_challenge_{split}.jsonl")
        logger.info("Processing split '%s' (%d examples)...", split, len(ds_dict[split]))
        summary = prepare_split(ds_dict[split], split, out_file)

        print(f"Split: {summary['split'].upper()}")
        print(f"  - Count: {summary['count']} examples")
        print(f"  - Output: {summary['output_path']}")
        print(f"  - Gold Key Distribution: {summary['key_distribution']}")
        print(f"  - Choices Lengths: {summary['choice_count_distribution']}")
        print("-" * 70)

    print("Dataset preparation complete. All splits saved cleanly.\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
