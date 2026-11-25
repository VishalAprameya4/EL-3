"""Export graded finance labels into Laya's Boolean JSONL fine-tuning schema."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from src.finance_labeling import PROMPT_VERSION, TARGET_MODEL, sha256_file  # noqa: E402
from src.finance_laya_task import QUESTION_ID, to_laya_training_row  # noqa: E402
from src.financial_phrasebank import read_jsonl, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "qwen2.5-1.5b_train_labels.jsonl",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="train",
        help="Test is intentionally excluded until a final evaluation is authorized.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "laya_boolean_train.jsonl",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional output metadata path; defaults beside --output.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def latest_by_item_id(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        item_id = record.get("item_id")
        if not isinstance(item_id, str):
            raise ValueError(f"A label record in {path} has no item_id")
        latest[item_id] = record
    return latest


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite {args.output}; use --overwrite after reviewing it.")
    metadata_output = args.metadata_output or args.output.with_suffix(".metadata.json")
    if metadata_output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite {metadata_output}; use --overwrite after reviewing it."
        )

    latest = latest_by_item_id(args.labels)
    selected = [record for record in latest.values() if record.get("split") == args.split]
    selected.sort(key=lambda record: record["item_id"])
    valid_rows: list[dict[str, Any]] = []
    skipped = Counter()
    for record in selected:
        if record.get("model_name") != TARGET_MODEL:
            raise ValueError(
                f"Record {record['item_id']} was labeled by {record.get('model_name')!r}, "
                f"not pinned model {TARGET_MODEL!r}"
            )
        if record.get("prompt_version") != PROMPT_VERSION:
            raise ValueError(
                f"Record {record['item_id']} uses unexpected prompt version "
                f"{record.get('prompt_version')!r}"
            )
        try:
            valid_rows.append(to_laya_training_row(record))
        except ValueError as error:
            skipped[str(error)] += 1

    if not valid_rows:
        raise SystemExit(f"No graded {args.split} labels are available to export from {args.labels}")
    write_jsonl(args.output, valid_rows)

    targets = Counter(
        row["expected"][QUESTION_ID] for row in valid_rows
    )
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "labels_path": str(args.labels),
        "labels_sha256": sha256_file(args.labels),
        "split": args.split,
        "question_id": QUESTION_ID,
        "model_name": TARGET_MODEL,
        "prompt_version": PROMPT_VERSION,
        "exported_rows": len(valid_rows),
        "target_counts": {"YES": targets[True], "NO": targets[False]},
        "skipped_records": dict(sorted(skipped.items())),
        "test_policy": "not exportable by this command",
    }
    metadata_output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote Laya {args.split} data: {args.output}")
    print(f"Wrote metadata: {metadata_output}")
    print(f"Exported graded rows: {len(valid_rows)}")
    print(f"Boolean targets: YES={targets[True]}, NO={targets[False]}")
    print(f"Skipped records: {dict(sorted(skipped.items()))}")


if __name__ == "__main__":
    main()
