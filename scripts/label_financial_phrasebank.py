"""Resumably label Financial PhraseBank training or validation rows with local Qwen."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from src.finance_labeling import (  # noqa: E402
    DECODING_OPTIONS,
    LABEL_SCHEMA_VERSION,
    PROMPT_VERSION,
    TARGET_MODEL,
    get_ollama_model_info,
    label_record,
    prompt_fingerprint,
    sha256_file,
)
from src.financial_phrasebank import read_jsonl, validate_manifest_rows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "manifest.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "qwen2.5-1.5b_train_labels.jsonl",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="train",
        help="The held-out test split is intentionally not labelable by this command.",
    )
    parser.add_argument("--limit", type=int, required=True, help="Deterministic maximum item count.")
    parser.add_argument("--model", choices=(TARGET_MODEL,), default=TARGET_MODEL)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--keep-alive", default="30m")
    parser.add_argument(
        "--retry-runtime-failures",
        action="store_true",
        help="Append another attempt for rows whose most recent Ollama call failed.",
    )
    parser.add_argument(
        "--audit-rows",
        type=int,
        default=0,
        help="Print this many compact audit rows from the selected sample.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.audit_rows < 0:
        parser.error("--audit-rows cannot be negative")
    return args


def select_rows(manifest_rows: list[dict[str, Any]], split: str, limit: int) -> list[dict[str, Any]]:
    candidates = [row for row in manifest_rows if row["split"] == split]
    candidates.sort(key=lambda row: (row["pilot_rank"], row["item_id"]))
    if limit > len(candidates):
        raise ValueError(f"Requested {limit} {split} rows, but manifest has only {len(candidates)}")
    return candidates[:limit]


def latest_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(record, dict) or "item_id" not in record:
                raise ValueError(f"Record on line {line_number} of {path} lacks item_id")
            latest[record["item_id"]] = record
    return latest


def metadata_for_run(
    *,
    manifest_path: Path,
    split: str,
    model_info: dict[str, Any],
    base_url: str,
    timeout_seconds: float,
    keep_alive: str,
) -> dict[str, Any]:
    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "split": split,
        "model": model_info,
        "base_url": base_url,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "decoding": DECODING_OPTIONS,
        "timeout_seconds": timeout_seconds,
        "keep_alive": keep_alive,
    }


def verify_or_write_metadata(path: Path, expected: dict[str, Any]) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return
    observed = json.loads(path.read_text(encoding="utf-8"))
    immutable_keys = (
        "schema_version",
        "manifest_sha256",
        "split",
        "model",
        "prompt_version",
        "prompt_sha256",
        "decoding",
    )
    mismatches = [key for key in immutable_keys if observed.get(key) != expected.get(key)]
    if mismatches:
        raise ValueError(
            f"Existing metadata at {path} does not match this run for {mismatches}. "
            "Choose a new output path rather than mixing configurations."
        )


def completed(record: dict[str, Any], retry_runtime_failures: bool) -> bool:
    return record.get("runtime_status") == "success" or not retry_runtime_failures


def summarize(selected: list[dict[str, Any]], records_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    latest = [records_by_id[row["item_id"]] for row in selected if row["item_id"] in records_by_id]
    outcome_counts = Counter(record.get("outcome", "missing") for record in latest)
    runtime_counts = Counter(record.get("runtime_status", "missing") for record in latest)
    parse_counts = Counter(record.get("parse_status", "missing") for record in latest)
    correct = outcome_counts["correct"]
    wrong = outcome_counts["wrong"]
    ungradable = outcome_counts["ungradable"]
    graded = correct + wrong
    return {
        "selected": len(selected),
        "recorded": len(latest),
        "correct": correct,
        "wrong": wrong,
        "ungradable": ungradable,
        "graded_accuracy": (correct / graded) if graded else None,
        "runtime_status_counts": dict(sorted(runtime_counts.items())),
        "parse_status_counts": dict(sorted(parse_counts.items())),
    }


def compact(value: Any, width: int) -> str:
    if value is None:
        return "-"
    text = " ".join(str(value).split())
    return text if len(text) <= width else f"{text[:width - 1]}…"


def print_audit(selected: list[dict[str, Any]], records_by_id: dict[str, dict[str, Any]], count: int) -> None:
    if count == 0:
        return
    print("Audit rows (latest attempt per selected item):")
    print("item_id                         gold      pred      outcome     status       sec   raw")
    for manifest_row in selected[:count]:
        record = records_by_id.get(manifest_row["item_id"], {})
        print(
            f"{compact(manifest_row['item_id'], 31):31} "
            f"{compact(record.get('gold_sentiment'), 9):9} "
            f"{compact(record.get('parsed_prediction'), 9):9} "
            f"{compact(record.get('outcome'), 11):11} "
            f"{compact(record.get('runtime_status'), 12):12} "
            f"{compact(record.get('latency_seconds'), 5):>5} "
            f"{compact(record.get('raw_response'), 34)}"
        )


def main() -> None:
    args = parse_args()
    manifest_rows = read_jsonl(args.manifest)
    validate_manifest_rows(manifest_rows)
    selected = select_rows(manifest_rows, args.split, args.limit)
    model_info = get_ollama_model_info(args.base_url, args.model)
    print(
        "Verified local Ollama model: "
        f"{model_info['name']} (digest={model_info.get('digest')}, size={model_info.get('size_bytes')})"
    )

    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    run_metadata = metadata_for_run(
        manifest_path=args.manifest,
        split=args.split,
        model_info=model_info,
        base_url=args.base_url,
        timeout_seconds=args.timeout_seconds,
        keep_alive=args.keep_alive,
    )
    verify_or_write_metadata(metadata_path, run_metadata)

    latest = latest_records(args.output)
    pending: list[dict[str, Any]] = []
    for row in selected:
        prior = latest.get(row["item_id"])
        if prior is None or not completed(prior, args.retry_runtime_failures):
            pending.append(row)

    started = time.perf_counter()
    newly_written = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output_file:
        for index, row in enumerate(pending, start=1):
            prior = latest.get(row["item_id"])
            attempt = int(prior.get("attempt", 0)) + 1 if prior else 1
            record = label_record(
                row,
                model_info=model_info,
                base_url=args.base_url,
                timeout_seconds=args.timeout_seconds,
                keep_alive=args.keep_alive,
                attempt=attempt,
            )
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            output_file.flush()
            latest[row["item_id"]] = record
            newly_written += 1
            if index == len(pending) or index % 10 == 0:
                print(f"Progress: {index}/{len(pending)} newly attempted")

    elapsed_seconds = round(time.perf_counter() - started, 3)
    summary = summarize(selected, latest)
    print(
        "Final summary: "
        f"split={args.split}, selected={summary['selected']}, newly_attempted={newly_written}, "
        f"recorded={summary['recorded']}, correct={summary['correct']}, wrong={summary['wrong']}, "
        f"ungradable={summary['ungradable']}, graded_accuracy="
        f"{summary['graded_accuracy'] if summary['graded_accuracy'] is not None else 'n/a'}, "
        f"elapsed_seconds={elapsed_seconds}"
    )
    print(f"Runtime statuses: {summary['runtime_status_counts']}")
    print(f"Parse statuses: {summary['parse_status_counts']}")
    print(f"Labels: {args.output}")
    print(f"Run metadata: {metadata_path}")
    print_audit(selected, latest, args.audit_rows)


if __name__ == "__main__":
    main()
