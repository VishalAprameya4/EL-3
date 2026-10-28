#!/usr/bin/env python3
"""
GSM8K Answer Generation Script for Laya Router.
Generates answers from qwen2.5:1.5b via Ollama for GSM8K problems.

Optimized with persistent HTTP session, GPU keep-alive, context limits,
and thread-safe concurrency for high throughput on GPU (e.g. RTX 5060).

Usage:
    python datasets/gsm8k/scripts/generate_answers.py --limit 20 --output data/gsm8k/pilot_answers.jsonl
    python datasets/gsm8k/scripts/generate_answers.py --resume --output data/gsm8k/gsm8k_train_answers.jsonl
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
import os
import sys
import threading
from typing import Any, Dict, List, Optional

from datasets import load_dataset
import requests
from tqdm import tqdm

# Ensure local script directory and repo root are accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from utils import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_URL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_TEMPERATURE,
    TARGET_MODEL,
    append_jsonl_record,
    call_ollama_chat,
    check_ollama_status,
    create_http_session,
    extract_gold_answer,
    load_processed_ids,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("gsm8k_generate")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate answers for GSM8K questions using Ollama (qwen2.5:1.5b)"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="openai/gsm8k",
        help="HuggingFace dataset repository (default: openai/gsm8k)",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="main",
        help="HuggingFace dataset configuration (default: main)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to generate answers for (default: train)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples to process (default: all)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting index offset (default: 0)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="data/gsm8k/pilot_answers.jsonl",
        help="Output JSONL file path (default: data/gsm8k/pilot_answers.jsonl)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip already processed example_ids in output file (default: True)",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama base URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=TARGET_MODEL,
        help=f"Target Ollama model (default: {TARGET_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens to generate (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help=f"Context window size (default: {DEFAULT_NUM_CTX})",
    )
    parser.add_argument(
        "--keep-alive",
        type=str,
        default=DEFAULT_KEEP_ALIVE,
        help=f"Ollama keep-alive duration in VRAM (default: {DEFAULT_KEEP_ALIVE})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of concurrent worker threads (default: 2 for RTX 5060)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"Request timeout in seconds (default: {DEFAULT_REQUEST_TIMEOUT})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries per example on failure (default: 3)",
    )
    return parser.parse_args()


def process_example(
    ex: Dict[str, Any],
    session: requests.Session,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Generates an answer for a single GSM8K example."""
    question = ex["question"]
    raw_gold = ex["answer"]
    example_id = ex["example_id"]
    split_index = ex["split_index"]

    gold_answer, gold_status = extract_gold_answer(raw_gold)

    chat_res = call_ollama_chat(
        question=question,
        base_url=args.ollama_url,
        model=args.model,
        temperature=args.temperature,
        num_predict=args.max_tokens,
        num_ctx=args.num_ctx,
        keep_alive=args.keep_alive,
        session=session,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    record: Dict[str, Any] = {
        "example_id": example_id,
        "split": args.split,
        "split_index": split_index,
        "question": question,
        "raw_gold_answer": raw_gold,
        "extracted_gold_answer": gold_answer,
        "gold_extraction_status": gold_status,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "num_ctx": args.num_ctx,
        "raw_model_response": chat_res["raw_response"],
        "generation_status": chat_res["status"],
        "latency_seconds": chat_res["latency_seconds"],
        "eval_count": chat_res["eval_count"],
        "tokens_per_second": chat_res["tokens_per_second"],
        "error_message": chat_res["error_message"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return record


def main():
    args = parse_args()

    # Preflight Ollama check
    is_ok, msg = check_ollama_status(args.ollama_url, args.model)
    if not is_ok:
        logger.error("Preflight Ollama check failed: %s", msg)
        sys.exit(1)
    logger.info("Preflight OK: %s", msg)

    # Load dataset
    logger.info("Loading %s (%s, split=%s)...", args.dataset_name, args.config_name, args.split)
    try:
        ds = load_dataset(args.dataset_name, args.config_name, split=args.split)
    except Exception as e:
        logger.error("Failed to load dataset %s: %s", args.dataset_name, e)
        sys.exit(1)

    total_available = len(ds)
    logger.info("Loaded %d examples from %s [%s]", total_available, args.dataset_name, args.split)

    # Slice dataset according to offset and limit
    end_idx = total_available if args.limit is None else min(total_available, args.offset + args.limit)
    indices = list(range(args.offset, end_idx))
    logger.info("Target index range: [%d, %d) (%d examples)", args.offset, end_idx, len(indices))

    # Output file handling and resumption
    output_file = os.path.abspath(args.output_file)
    processed_ids: Set[str] = set()

    if args.resume:
        processed_ids = load_processed_ids(output_file)
        if processed_ids:
            logger.info("Resuming: Found %d existing records in %s", len(processed_ids), output_file)
    else:
        if os.path.exists(output_file):
            logger.warning("Resume disabled. Truncating existing file: %s", output_file)
            with open(output_file, "w", encoding="utf-8") as f:
                pass

    # Filter out examples already processed
    items_to_process = []
    for idx in indices:
        item = ds[idx]
        eid = f"gsm8k_{args.split}_{idx:05d}"
        if eid not in processed_ids:
            items_to_process.append({
                "example_id": eid,
                "split_index": idx,
                "question": item["question"],
                "answer": item["answer"],
            })

    logger.info(
        "Examples remaining to process: %d (Skipped %d completed)",
        len(items_to_process),
        len(indices) - len(items_to_process),
    )

    if not items_to_process:
        logger.info("All targeted examples are already completed. Nothing to generate.")
        return

    write_lock = threading.Lock()
    session = create_http_session(pool_connections=args.concurrency, pool_maxsize=args.concurrency * 2)

    success_count = 0
    failure_count = 0
    total_latency = 0.0

    logger.info(
        "Starting generation with %d concurrent threads (model: %s, keep_alive: %s)...",
        args.concurrency,
        args.model,
        args.keep_alive,
    )

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(process_example, item, session, args): item["example_id"]
            for item in items_to_process
        }

        with tqdm(total=len(items_to_process), desc="Generating answers") as pbar:
            for fut in as_completed(futures):
                record = fut.result()
                with write_lock:
                    append_jsonl_record(output_file, record)

                if record["generation_status"] == "success":
                    success_count += 1
                else:
                    failure_count += 1

                total_latency += record["latency_seconds"]
                pbar.update(1)

    avg_latency = round(total_latency / len(items_to_process), 2) if items_to_process else 0
    logger.info(
        "Generation complete! Processed: %d | Success: %d | Failures: %d | Avg Latency: %.2fs/ex",
        len(items_to_process),
        success_count,
        failure_count,
        avg_latency,
    )
    logger.info("Saved to: %s", output_file)


if __name__ == "__main__":
    main()
