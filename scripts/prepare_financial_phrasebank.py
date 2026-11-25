"""Build a duplicate-safe deterministic Financial PhraseBank pilot manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from src.financial_phrasebank import (  # noqa: E402
    ARCHIVE_MEMBER,
    DATASET_ENCODING,
    DATASET_SUBSET,
    build_manifest_rows,
    manifest_summary,
    sha256_file,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=REPO_ROOT / "Datasets" / "FinancialPhraseBank-v1.0.zip",
        help="Source archive tracked in upstream/main.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "financial_phrasebank_75" / "manifest.jsonl",
        help="Local JSONL manifest path (data/ is Git-ignored).",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional local metadata JSON path; defaults beside --output.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing generated manifest after rebuilding it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing manifest {args.output}. "
            "Use --overwrite after reviewing it."
        )
    metadata_output = args.metadata_output or args.output.with_suffix(".metadata.json")
    if metadata_output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing metadata {metadata_output}. "
            "Use --overwrite after reviewing it."
        )

    rows = build_manifest_rows(args.archive)
    summary = manifest_summary(rows)
    write_jsonl(args.output, rows)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_archive": str(args.archive),
        "source_archive_sha256": sha256_file(args.archive),
        "archive_member": ARCHIVE_MEMBER,
        "encoding": DATASET_ENCODING,
        "subset": DATASET_SUBSET,
        "split_policy": "content-hash group assignment, 80% train / 10% validation / 10% test",
        "summary": summary,
    }
    metadata_output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote manifest: {args.output}")
    print(f"Wrote metadata: {metadata_output}")
    print(f"Archive member: {ARCHIVE_MEMBER} ({DATASET_ENCODING})")
    print(f"Rows: {summary['rows']}")
    print(f"Unique sentence groups: {summary['unique_sentence_groups']}")
    print(f"Duplicate sentence groups: {summary['duplicate_sentence_groups']}")
    print(f"Duplicate rows beyond first occurrence: {summary['duplicate_rows']}")
    print(f"Split counts: {summary['split_counts']}")
    print(f"Gold label counts: {summary['label_counts']}")


if __name__ == "__main__":
    main()
