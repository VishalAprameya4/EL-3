#!/usr/bin/env python3
"""
ARC-Challenge Dataset Preparation Script for Laya Router.
Downloads the official Hugging Face dataset (allenai/ai2_arc, config: ARC-Challenge)
and standardizes train, validation, and test splits into canonical JSONL files.

Usage:
    python datasets/arc_challenge/scripts/prepare_dataset.py
    python datasets/arc_challenge/scripts/prepare_dataset.py --splits train validation test
"""

import argparse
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
        default="data/arc_challenge",
        help="Output directory for prepared JSONL files (default: data/arc_challenge)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        help="Splits to prepare (default: train validation test)",
    )
    return parser.parse_args()


def prepare_split(
    dataset_name: str,
    config_name: str,
    split_name: str,
    output_dir: str,
) -> str:
    """Loads a split from Hugging Face and saves standardized JSONL."""
    logger.info("Loading %s [%s] split '%s'...", dataset_name, config_name, split_name)
    ds = load_dataset(dataset_name, config_name, split=split_name)

    os.makedirs(output_dir, exist_ok=True)
    out_filename = f"arc_challenge_{split_name}.jsonl"
    out_path = os.path.join(output_dir, out_filename)

    total_records = len(ds)
    logger.info("Standardizing %d records to %s...", total_records, out_path)

    seen_ids = set()
    duplicate_count = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            raw_id = row.get("id", f"{split_name}_{idx}")
            if raw_id in seen_ids:
                duplicate_count += 1
                logger.warning("Duplicate ID detected in split %s: %s", split_name, raw_id)
            seen_ids.add(raw_id)

            choices = parse_raw_choices(row.get("choices", {}))
            raw_answer_key = row.get("answerKey", "")
            canon_gold = canonicalize_choice_label(raw_answer_key)
            prompt = format_question_prompt(row.get("question", ""), choices)

            record: Dict[str, Any] = {
                "example_id": f"arc_challenge_{split_name}_{idx:05d}",
                "original_id": raw_id,
                "split": split_name,
                "split_index": idx,
                "question": row.get("question", "").strip(),
                "choices": choices,
                "raw_gold_choice": raw_answer_key,
                "canonical_gold_choice": canon_gold,
                "formatted_prompt": prompt,
                "prepared_at": datetime.now(timezone.utc).isoformat(),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(
        "Split '%s' complete: %d records saved to %s (duplicates: %d)",
        split_name,
        total_records,
        out_path,
        duplicate_count,
    )
    return out_path


def main():
    args = parse_args()
    logger.info("Starting ARC-Challenge dataset preparation...")
    for split in args.splits:
        prepare_split(
            dataset_name=args.dataset_name,
            config_name=args.config_name,
            split_name=split,
            output_dir=args.output_dir,
        )
    logger.info("ARC-Challenge preparation completed successfully!")


if __name__ == "__main__":
    main()
