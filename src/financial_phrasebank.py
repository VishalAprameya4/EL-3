"""Deterministic preparation helpers for Financial PhraseBank v1.0.

The pilot deliberately uses only ``Sentences_75Agree.txt``.  The agreement
subsets in the archive overlap, so combining them would duplicate examples and
make an evaluation split hard to interpret.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
import unicodedata
import zipfile


ARCHIVE_MEMBER = "FinancialPhraseBank-v1.0/Sentences_75Agree.txt"
DATASET_NAME = "FinancialPhraseBank-v1.0"
DATASET_SUBSET = "75Agree"
DATASET_ENCODING = "iso-8859-1"
MANIFEST_SCHEMA_VERSION = "financial-phrasebank-manifest-v1"
SPLIT_VERSION = "financial-phrasebank-75-split-v1"
PILOT_ORDER_VERSION = "financial-phrasebank-75-pilot-order-v1"
VALID_SENTIMENTS = frozenset({"positive", "neutral", "negative"})


def sha256_text(value: str) -> str:
    """Return a UTF-8 SHA-256 digest for a stable text value."""

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return a SHA-256 digest without loading a whole archive into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as archive_file:
        for block in iter(lambda: archive_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sentence(sentence: str) -> str:
    """Canonicalize a sentence for duplicate grouping and content-derived IDs."""

    normalized = unicodedata.normalize("NFC", sentence).strip()
    if not normalized:
        raise ValueError("Financial PhraseBank contains an empty sentence")
    return normalized


def sentence_group_id(sentence: str) -> str:
    """Return the duplicate-group ID for a canonical source sentence."""

    return f"fpb75-g-{sha256_text(canonical_sentence(sentence))[:24]}"


def split_for_group(group_id: str) -> str:
    """Assign a duplicate group to an 80/10/10 train/validation/test split."""

    bucket = int(sha256_text(f"{SPLIT_VERSION}:{group_id}")[:12], 16) % 10_000
    if bucket < 8_000:
        return "train"
    if bucket < 9_000:
        return "validation"
    return "test"


def pilot_rank_for_group(group_id: str) -> str:
    """Return a deterministic, versioned ordering key for local pilot samples."""

    return sha256_text(f"{PILOT_ORDER_VERSION}:{group_id}")


def parse_phrasebank_line(raw_line: str, source_line: int) -> tuple[str, str]:
    """Parse one documented ``sentence@sentiment`` record."""

    if "@" not in raw_line:
        raise ValueError(f"Line {source_line} does not contain the @ separator")
    sentence, sentiment = raw_line.rsplit("@", 1)
    sentence = canonical_sentence(sentence)
    sentiment = sentiment.strip().lower()
    if sentiment not in VALID_SENTIMENTS:
        raise ValueError(
            f"Line {source_line} has unsupported sentiment {sentiment!r}; "
            f"expected one of {sorted(VALID_SENTIMENTS)}"
        )
    return sentence, sentiment


def build_manifest_rows(archive_path: Path) -> list[dict[str, Any]]:
    """Load the selected subset directly from the source ZIP into manifest rows.

    ``item_id`` is content-derived plus a stable occurrence index for repeated
    source sentences.  ``sentence_group_id`` is content-derived only, making
    the train/validation/test assignment identical for duplicate sentences.
    """

    try:
        with zipfile.ZipFile(archive_path) as archive:
            payload = archive.read(ARCHIVE_MEMBER)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Financial PhraseBank archive not found: {archive_path}") from error
    except KeyError as error:
        raise ValueError(
            f"Archive {archive_path} does not contain {ARCHIVE_MEMBER!r}"
        ) from error

    try:
        decoded = payload.decode(DATASET_ENCODING)
    except UnicodeDecodeError as error:
        raise ValueError(
            f"Could not decode {ARCHIVE_MEMBER} as {DATASET_ENCODING}"
        ) from error

    archive_digest = sha256_file(archive_path)
    rows: list[dict[str, Any]] = []
    occurrences: defaultdict[str, int] = defaultdict(int)
    labels_by_group: defaultdict[str, set[str]] = defaultdict(set)

    for source_line, raw_line in enumerate(decoded.splitlines(), start=1):
        if not raw_line.strip():
            continue
        sentence, gold_sentiment = parse_phrasebank_line(raw_line, source_line)
        group_id = sentence_group_id(sentence)
        occurrences[group_id] += 1
        labels_by_group[group_id].add(gold_sentiment)
        rows.append(
            {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "item_id": f"{group_id}-{occurrences[group_id]:04d}",
                "sentence_group_id": group_id,
                "source_line": source_line,
                "dataset": DATASET_NAME,
                "subset": DATASET_SUBSET,
                "archive_member": ARCHIVE_MEMBER,
                "archive_sha256": archive_digest,
                "encoding": DATASET_ENCODING,
                "sentence": sentence,
                "gold_sentiment": gold_sentiment,
                "split": split_for_group(group_id),
                "pilot_rank": pilot_rank_for_group(group_id),
            }
        )

    conflicting_groups = {
        group_id: sorted(labels)
        for group_id, labels in labels_by_group.items()
        if len(labels) > 1
    }
    if conflicting_groups:
        raise ValueError(
            "Identical Financial PhraseBank sentences have conflicting labels: "
            f"{conflicting_groups}"
        )

    validate_manifest_rows(rows)
    return rows


def validate_manifest_rows(rows: Iterable[dict[str, Any]]) -> None:
    """Check the invariants needed to protect the held-out test split."""

    item_ids: set[str] = set()
    group_splits: dict[str, str] = {}
    group_sentences: dict[str, str] = {}
    for row in rows:
        item_id = row["item_id"]
        if item_id in item_ids:
            raise ValueError(f"Duplicate item_id in manifest: {item_id}")
        item_ids.add(item_id)

        group_id = row["sentence_group_id"]
        split = row["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split {split!r} for {item_id}")
        previous_split = group_splits.setdefault(group_id, split)
        if previous_split != split:
            raise ValueError(f"Duplicate group {group_id} crosses split boundaries")

        sentence = row["sentence"]
        previous_sentence = group_sentences.setdefault(group_id, sentence)
        if previous_sentence != sentence:
            raise ValueError(f"Group {group_id} contains unequal sentence text")

        if row["gold_sentiment"] not in VALID_SENTIMENTS:
            raise ValueError(f"Invalid gold sentiment for {item_id}")


def manifest_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return compact counts used by the preparation command and run notes."""

    materialized = list(rows)
    split_counts = Counter(row["split"] for row in materialized)
    label_counts = Counter(row["gold_sentiment"] for row in materialized)
    group_counts = Counter(row["sentence_group_id"] for row in materialized)
    duplicate_groups = sum(count > 1 for count in group_counts.values())
    duplicate_rows = sum(count - 1 for count in group_counts.values() if count > 1)
    return {
        "rows": len(materialized),
        "unique_sentence_groups": len(group_counts),
        "duplicate_sentence_groups": duplicate_groups,
        "duplicate_rows": duplicate_rows,
        "split_counts": dict(sorted(split_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file with line-numbered errors."""

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
            if not isinstance(value, dict):
                raise ValueError(f"Line {line_number} of {path} is not an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write UTF-8 JSONL deterministically in the supplied row order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
