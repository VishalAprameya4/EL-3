"""
Shared JSONL file handling utilities for incremental saving, resumability,
and duplicate protection across Laya Router dataset pipelines.
"""

import json
import os
from typing import Any, Dict, Set


def load_processed_ids(filepath: str, id_key: str = "example_id") -> Set[str]:
    """
    Loads existing example identifiers from a JSONL file to enable idempotent resumption.
    Returns a set of string IDs. Missing or malformed lines are skipped safely.
    """
    if not os.path.exists(filepath):
        return set()
    processed = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                eid = record.get(id_key)
                if eid is not None:
                    processed.add(str(eid))
            except json.JSONDecodeError:
                continue
    return processed


def append_jsonl_record(filepath: str, record: Dict[str, Any]) -> None:
    """
    Appends a single JSON record to a JSONL file with immediate flush.
    Ensures directory structure exists prior to writing.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
