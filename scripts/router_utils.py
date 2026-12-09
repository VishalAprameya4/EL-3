"""Shared router configuration, pinned model resolution, and deterministic truncation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PINNED_MODEL_ID = "convaiinnovations/laya"
PINNED_REVISION = "246177e5cb70334c9831c0730864a93c836aac8f"
DEFAULT_QUESTION_CONFIG = Path("config/router_question.json")


def load_router_question(path: Path = DEFAULT_QUESTION_CONFIG) -> Dict[str, Any]:
    """Load the frozen router question configuration."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_questions_dict(cfg: Dict[str, Any], *, reverse_options: bool = False) -> Dict[str, Any]:
    """Build the Laya `questions` dict from config/router_question.json."""
    criteria = cfg["criteria"]
    if reverse_options:
        keys = list(criteria.keys())
        criteria = {k: criteria[k] for k in reversed(keys)}
    else:
        criteria = dict(criteria)
    return {
        cfg["question_name"]: {
            "type": cfg["type"],
            "instructions": cfg["instructions"],
            "criteria": criteria,
        }
    }


def resolve_pinned_model_dir(
    model_id: str = PINNED_MODEL_ID,
    revision: str = PINNED_REVISION,
) -> str:
    """Resolve/download the pinned HuggingFace Laya checkpoint to a local directory."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_id,
        revision=revision,
        allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"],
    )


def compute_state_token_budget(
    tok: Any,
    cfg: Dict[str, Any],
    max_len: int = 512,
    head_max_len: int = 192,
) -> int:
    """Compute the exact token room available for `state` after the question head.

    Uses the minimum room across normal and reversed option order so option shuffling
    never causes silent truncation inside Laya's `build_sequence`.
    """
    import laya.train as lt

    qname = cfg["question_name"]
    rooms = []
    for rev in (False, True):
        q = build_questions_dict(cfg, reverse_options=rev)[qname]
        head_ids, _, _ = lt.build_head(tok, lt.to_internal(qname, q), head_max_len)
        rooms.append(max(0, max_len - len(head_ids) - 1))
    return min(rooms)


def truncate_message(
    text: str,
    tok: Any,
    max_tokens: int,
    separator: str = "\n...\n",
) -> Tuple[str, bool, int, int]:
    """Deterministically truncate `text` to at most `max_tokens` by keeping start and end.

    Returns:
        (output_text, was_truncated, original_token_count, final_token_count)
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    clean = text
    mask_tok = getattr(tok, "mask_token", None)
    if mask_tok and mask_tok in clean:
        clean = clean.replace(mask_tok, " ")

    ids = tok(clean, add_special_tokens=False)["input_ids"]
    orig_len = len(ids)
    if orig_len <= max_tokens:
        return text, False, orig_len, orig_len

    sep_ids = tok(separator, add_special_tokens=False)["input_ids"]
    # Reserve space for the separator; if max_tokens is tiny, skip separator.
    if max_tokens <= len(sep_ids) + 2:
        separator = ""
        sep_len = 0
    else:
        sep_len = len(sep_ids)

    budget = max_tokens - sep_len
    head_n = (budget + 1) // 2
    tail_n = budget - head_n

    # Decode head + tail and verify re-tokenized length fits within max_tokens.
    # BPE merging at boundaries can occasionally add 1-2 tokens, so shrink if needed.
    while True:
        head_text = tok.decode(ids[:head_n], skip_special_tokens=True) if head_n > 0 else ""
        tail_text = tok.decode(ids[-tail_n:], skip_special_tokens=True) if tail_n > 0 else ""
        candidate = f"{head_text}{separator}{tail_text}" if separator else f"{head_text}{tail_text}"
        cand_ids = tok(candidate, add_special_tokens=False)["input_ids"]
        if len(cand_ids) <= max_tokens or (head_n == 0 and tail_n == 0):
            return candidate, True, orig_len, len(cand_ids)
        if head_n >= tail_n and head_n > 0:
            head_n -= 1
        elif tail_n > 0:
            tail_n -= 1
