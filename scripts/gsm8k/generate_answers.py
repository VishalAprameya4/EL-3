#!/usr/bin/env python3
"""
GSM8K Answer Generation Script for Laya Router.
Generates answers from qwen2.5:1.5b via Ollama for GSM8K problems.

Optimized with persistent HTTP session, GPU keep-alive, context limits,
and thread-safe concurrency for high throughput on GPU (e.g. RTX 5060).

Usage:
    python scripts/gsm8k/generate_answers.py --limit 20 --output data/gsm8k/pilot_answers.jsonl
    python scripts/gsm8k/generate_answers.py --resume --output data/gsm8k/gsm8k_train_answers.jsonl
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

# Ensure scripts module is accessible
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.gsm8k.utils import (
    DEFAULT_OLLAMA_URL,
    TARGET_MODEL,
    append_jsonl_record,
    call_ollama_chat,
    check_ollama_status,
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
        help="HuggingFace dataset config (default: main)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to generate answers for (default: train)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=TARGET_MODEL,
        help=f"Ollama target model name (must be {TARGET_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help="Ollama base API URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="data/gsm8k/gsm8k_train_answers.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of examples to generate (e.g. 20 for pilot)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting index offset into dataset",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume generation by skipping existing example_ids in output file (default: True)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Number of concurrent worker threads (default: 2 for RTX 5060)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (must be 0.0 for deterministic router supervision)",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=512,
        help="Maximum tokens to generate per question (default: 512)",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=2048,
        help="Context window size (default: 2048)",
    )
    parser.add_argument(
        "--keep-alive",
        type=str,
        default="60m",
        help="Model stay-loaded duration in VRAM (default: 60m)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60s)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries for transient HTTP/Ollama errors (default: 3)",
    )
    return parser.parse_args()


def process_item(
    idx: int,
    item: Dict[str, Any],
    args: argparse.Namespace,
    session: requests.Session,
) -> Dict[str, Any]:
    example_id = f"gsm8k_{args.split}_{idx:05d}"
    question = item["question"]
    gold_raw = item["answer"]

    # Extract gold numerical answer
    extracted_gold, gold_status = extract_gold_answer(gold_raw)

    # Call Ollama with persistent session and GPU optimizations
    call_res = call_ollama_chat(
        question=question,
        base_url=args.ollama_url,
        model=args.model,
        temperature=args.temperature,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        keep_alive=args.keep_alive,
        session=session,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    gen_status = call_res["status"]
    if gen_status != "success":
        logger.warning(
            "Example %s failed with status '%s': %s",
            example_id,
            gen_status,
            call_res.get("error_message"),
        )

    return {
        "example_id": example_id,
        "index": idx,
        "split": args.split,
        "question": question,
        "gold_answer": gold_raw,
        "extracted_gold_answer": extracted_gold,
        "gold_extraction_status": gold_status,
        "model_name": args.model,
        "temperature": args.temperature,
        "raw_model_response": call_res.get("raw_response"),
        "generation_status": gen_status,
        "error_message": call_res.get("error_message"),
        "latency_seconds": call_res.get("latency_seconds"),
        "eval_count": call_res.get("eval_count"),
        "tokens_per_second": call_res.get("tokens_per_second"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def main():
    args = parse_args()

    # Safety check: enforce target model
    if args.model != TARGET_MODEL:
        logger.error(
            "Target model mismatch! Laya router is strictly being trained to predict "
            "correctness for '%s', but '%s' was specified. Aborting.",
            TARGET_MODEL,
            args.model,
        )
        sys.exit(1)

    # Safety check: verify Ollama reachability and model availability
    logger.info("Checking Ollama status at %s for model '%s'...", args.ollama_url, args.model)
    is_ok, msg = check_ollama_status(args.ollama_url, args.model)
    if not is_ok:
        logger.error("Ollama preflight check failed: %s", msg)
        sys.exit(1)
    logger.info("Preflight OK: %s", msg)

    # Load dataset
    logger.info("Loading dataset '%s' (config: %s, split: %s)...", args.dataset_name, args.config_name, args.split)
    try:
        ds = load_dataset(args.dataset_name, args.config_name, split=args.split)
    except Exception as e:
        logger.error("Failed to load dataset: %s", e)
        sys.exit(1)

    total_dataset_size = len(ds)
    logger.info("Loaded split '%s' with %d total examples.", args.split, total_dataset_size)

    # Determine subset indices
    start_idx = max(0, args.offset)
    end_idx = total_dataset_size
    if args.limit is not None:
        end_idx = min(start_idx + args.limit, total_dataset_size)
    target_count = end_idx - start_idx
    logger.info(
        "Target range: index %d to %d (%d items), Concurrency: %d workers.",
        start_idx,
        end_idx,
        target_count,
        args.concurrency,
    )

    # Handle resumability and fresh starts
    processed_ids = set()
    if not args.resume and os.path.exists(args.output_file):
        logger.info("Fresh run requested (--no-resume). Truncating existing output file: %s", args.output_file)
        open(args.output_file, "w", encoding="utf-8").close()
    elif args.resume and os.path.exists(args.output_file):
        processed_ids = load_processed_ids(args.output_file)
        logger.info("Resume mode active. Found %d already-generated records in '%s'.", len(processed_ids), args.output_file)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)

    # Filter target indices to process
    indices_to_process = [
        idx for idx in range(start_idx, end_idx)
        if not (args.resume and f"gsm8k_{args.split}_{idx:05d}" in processed_ids)
    ]
    skipped_count = target_count - len(indices_to_process)
    logger.info("Items to generate: %d, Already completed (skipped): %d", len(indices_to_process), skipped_count)

    session = requests.Session()
    file_lock = threading.Lock()
    success_count = 0
    failure_count = 0

    pbar = tqdm(total=len(indices_to_process), desc="Generating answers", unit="ex")

    def on_record_done(record: Dict[str, Any]):
        nonlocal success_count, failure_count
        with file_lock:
            append_jsonl_record(args.output_file, record)
            processed_ids.add(record["example_id"])
            if record["generation_status"] == "success":
                success_count += 1
            else:
                failure_count += 1
            pbar.update(1)
            pbar.set_postfix({
                "ok": success_count,
                "failed": failure_count,
                "tps": record.get("tokens_per_second") or 0,
            })

    if args.concurrency <= 1:
        # Sequential execution
        for idx in indices_to_process:
            rec = process_item(idx, ds[idx], args, session)
            on_record_done(rec)
    else:
        # Concurrent execution with controlled pool
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_idx = {
                executor.submit(process_item, idx, ds[idx], args, session): idx
                for idx in indices_to_process
            }
            for future in as_completed(future_to_idx):
                rec = future.result()
                on_record_done(rec)

    pbar.close()
    session.close()

    logger.info(
        "Answer generation completed. Newly generated: %d, Skipped: %d, Failed: %d. Output: %s",
        success_count,
        skipped_count,
        failure_count,
        args.output_file,
    )


if __name__ == "__main__":
    main()
