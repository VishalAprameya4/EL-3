#!/usr/bin/env python3
"""
ARC-Challenge Answer Generation Script for Laya Router.
Generates answers from qwen2.5:1.5b via Ollama for ARC-Challenge questions.

Usage:
    python datasets/arc_challenge/scripts/generate_answers.py --split train --limit 20 --output-file data/arc_challenge/pilot_answers.jsonl
    python datasets/arc_challenge/scripts/generate_answers.py --split train --resume --output-file data/arc_challenge/arc_challenge_train_answers.jsonl
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
import os
import sys
import threading
from typing import Any, Dict, List, Optional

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
    build_messages,
    call_ollama_chat,
    check_ollama_status,
    create_http_session,
    format_question_prompt,
    load_processed_ids,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("arc_generate")


def parse_args():
    default_dir = "data/arc_challenge" if os.path.exists("data/arc_challenge") else ("data/arc" if os.path.exists("data/arc") else "data/arc_challenge")
    parser = argparse.ArgumentParser(
        description="Generate answers for ARC-Challenge questions using Ollama (qwen2.5:1.5b)"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Input prepared JSONL file. If omitted, inferred from --split and --data-dir.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=default_dir,
        help=f"Directory containing prepared ARC JSONL files (default: {default_dir})",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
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
        default=None,
        help="Output JSONL file path (default: <data-dir>/arc_challenge_{split}_answers.jsonl)",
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
        help="Concurrent generation worker threads (default: 2)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Generation temperature (default: 0.0)",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens to predict (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help=f"Context window tokens (default: {DEFAULT_NUM_CTX})",
    )
    parser.add_argument(
        "--keep-alive",
        type=str,
        default=DEFAULT_KEEP_ALIVE,
        help=f"Ollama model keep-alive duration in VRAM (default: {DEFAULT_KEEP_ALIVE})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help="HTTP request timeout in seconds (default: 60.0)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retries per request on failure (default: 3)",
    )
    return parser.parse_args()


def process_arc_item(
    item: Dict[str, Any],
    args: argparse.Namespace,
    session: requests.Session,
) -> Dict[str, Any]:
    prompt = item.get("formatted_prompt")
    if not prompt:
        prompt = format_question_prompt(item["question"], item["choices"])

    messages = build_messages(prompt)
    call_res = call_ollama_chat(
        messages=messages,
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
            item["example_id"],
            gen_status,
            call_res.get("error_message"),
        )

    out_record = dict(item)
    out_record.update({
        "model_name": args.model,
        "temperature": args.temperature,
        "raw_model_response": call_res.get("raw_response"),
        "generation_status": gen_status,
        "error_message": call_res.get("error_message"),
        "latency_seconds": call_res.get("latency_seconds"),
        "eval_count": call_res.get("eval_count"),
        "tokens_per_second": call_res.get("tokens_per_second"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    })
    return out_record


def main():
    args = parse_args()

    if args.model != TARGET_MODEL:
        logger.error("Target model must be '%s', but '%s' was specified. Aborting.", TARGET_MODEL, args.model)
        sys.exit(1)

    input_file = args.input_file or os.path.join(args.data_dir, f"arc_challenge_{args.split}.jsonl")
    if not os.path.exists(input_file):
        # Fallback check
        alt_input = os.path.join("data/arc", f"arc_challenge_{args.split}.jsonl")
        if os.path.exists(alt_input):
            input_file = alt_input
        else:
            logger.error("Input prepared file not found: %s. Run prepare_dataset.py first.", input_file)
            sys.exit(1)

    output_file = args.output_file or os.path.join(args.data_dir, f"arc_challenge_{args.split}_answers.jsonl")

    logger.info("Checking Ollama status at %s for model '%s'...", args.ollama_url, args.model)
    is_ok, msg = check_ollama_status(args.ollama_url, args.model)
    if not is_ok:
        logger.error("Ollama preflight check failed: %s", msg)
        sys.exit(1)
    logger.info("Preflight OK: %s", msg)

    all_items = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_items.append(json.loads(line))

    total_items = len(all_items)
    start_idx = max(0, args.offset)
    end_idx = total_items
    if args.limit is not None:
        end_idx = min(start_idx + args.limit, total_items)
    target_items = all_items[start_idx:end_idx]

    logger.info("Split: %s | Total in file: %d | Target range: %d to %d (%d items)", args.split, total_items, start_idx, end_idx, len(target_items))

    processed_ids = set()
    if not args.resume and os.path.exists(output_file):
        logger.info("Fresh run requested (--no-resume). Truncating existing output file: %s", output_file)
        open(output_file, "w", encoding="utf-8").close()
    elif args.resume and os.path.exists(output_file):
        processed_ids = load_processed_ids(output_file)
        logger.info("Resume mode active. Found %d already-generated records in '%s'.", len(processed_ids), output_file)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    items_to_process = [it for it in target_items if not (args.resume and it["example_id"] in processed_ids)]
    skipped_count = len(target_items) - len(items_to_process)
    logger.info("Items to generate: %d, Already completed (skipped): %d", len(items_to_process), skipped_count)

    session = create_http_session(pool_connections=args.concurrency, pool_maxsize=args.concurrency * 2)
    file_lock = threading.Lock()
    success_count = 0
    failure_count = 0

    pbar = tqdm(total=len(items_to_process), desc=f"ARC {args.split} generation", unit="ex")

    def on_record_done(record: Dict[str, Any]):
        nonlocal success_count, failure_count
        with file_lock:
            append_jsonl_record(output_file, record)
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
        for it in items_to_process:
            rec = process_arc_item(it, args, session)
            on_record_done(rec)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_to_item = {
                executor.submit(process_arc_item, it, args, session): it
                for it in items_to_process
            }
            for future in as_completed(future_to_item):
                rec = future.result()
                on_record_done(rec)

    pbar.close()
    session.close()

    logger.info(
        "ARC answer generation completed. Newly generated: %d, Skipped: %d, Failed: %d. Output: %s",
        success_count,
        skipped_count,
        failure_count,
        output_file,
    )


if __name__ == "__main__":
    main()
