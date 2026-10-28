"""
Utilities for GSM8K answer generation and evaluation for Laya Router.
Reuses shared Ollama client and JSONL handling utilities.
"""

import logging
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure repository root is accessible for shared modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from shared.jsonl_utils import append_jsonl_record, load_processed_ids
from shared.ollama_utils import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_URL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_TEMPERATURE,
    TARGET_MODEL,
    call_ollama_chat as base_call_ollama_chat,
    check_ollama_status,
    create_http_session,
)

logger = logging.getLogger(__name__)

# Few-shot demonstration instructing model to solve step-by-step and end with #### <number>
FEW_SHOT_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a helpful math assistant. Solve the math problem step-by-step. "
            "At the very end of your response, output your final numerical answer on a new line "
            "prefixed with '#### ' (for example: '#### 42')."
        ),
    },
    {
        "role": "user",
        "content": "Betty picked 16 strawberries. She ate 4 and gave 5 to her brother. How many does she have left?",
    },
    {
        "role": "assistant",
        "content": (
            "Betty started with 16 strawberries.\n"
            "She ate 4: 16 - 4 = 12.\n"
            "She gave 5 away: 12 - 5 = 7.\n"
            "#### 7"
        ),
    },
]


def call_ollama_chat(
    question: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = TARGET_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    num_predict: int = DEFAULT_MAX_TOKENS,
    num_ctx: int = DEFAULT_NUM_CTX,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    session: Optional[Any] = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, Any]:
    """
    Sends question to Ollama chat endpoint with GSM8K few-shot prompt.
    """
    messages = list(FEW_SHOT_MESSAGES) + [{"role": "user", "content": question}]
    return base_call_ollama_chat(
        messages=messages,
        base_url=base_url,
        model=model,
        temperature=temperature,
        num_predict=num_predict,
        num_ctx=num_ctx,
        keep_alive=keep_alive,
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )


def extract_gold_answer(raw_answer: str) -> Tuple[Optional[str], str]:
    """
    Extracts the numerical gold answer from GSM8K's answer field following '####'.
    Returns (extracted_str, status).
    """
    if not raw_answer or not isinstance(raw_answer, str):
        return None, "empty_gold"
    if "####" not in raw_answer:
        return None, "missing_hash_delimiter"
    raw_gold = raw_answer.split("####")[-1].strip()
    first_token = raw_gold.split("\n")[0].strip()
    cleaned = first_token.replace("$", "").replace(",", "").strip()
    if not cleaned:
        return None, "empty_gold_after_hash"
    return cleaned, "gold_extracted"


def extract_predicted_answer(
    raw_response: Optional[str],
) -> Tuple[Optional[str], str, bool]:
    """
    Robust multi-strategy numerical answer extraction from model response text.
    Strategies:
      1. '#### <number>' (takes last occurrence)
      2. LaTeX '\\boxed{<number>}' (takes last occurrence)
      3. Explicit concluding phrases: 'final answer is <number>', etc.
      4. Fallback: non-intermediate number in concluding lines.

    Returns:
      (extracted_string, extraction_method, requires_manual_review)
    """
    if not raw_response or not isinstance(raw_response, str):
        return None, "empty_response", True

    text = raw_response.strip()
    num_pattern = r"[-+]?\$?\d+(?:,\d{3})*(?:\.\d+)?%?"

    # Strategy 1: #### delimiter (standard GSM8K convention) - take LAST match
    hash_matches = list(re.finditer(r"####\s*([^\n\r]+)", text))
    if hash_matches:
        cand = hash_matches[-1].group(1).strip()
        m = re.search(num_pattern, cand)
        if m:
            clean = clean_number_token(m.group(0))
            if clean:
                return clean, "hash_delimiter", False

    # Strategy 2: LaTeX \boxed{<num>} - take LAST match
    boxed_matches = list(re.finditer(r"\\boxed\{([^}]+)\}", text))
    if boxed_matches:
        cand = boxed_matches[-1].group(1).strip()
        m = re.search(num_pattern, cand)
        if m:
            clean = clean_number_token(m.group(0))
            if clean:
                return clean, "latex_boxed", False

    # Strategy 3: Explicit concluding phrases
    conclusion_patterns = [
        r"(?:the\s+)?final\s+answer\s+is[:\s]+(" + num_pattern + ")",
        r"(?:the\s+)?answer\s+is[:\s]+(" + num_pattern + ")",
        r"(?:total|result|leaves?|remains?|has|earned|makes?|costs?|spent|weight\s+is)[:\s]+(" + num_pattern + ")",
        r"(?:there\s+are|he\s+has|she\s+has|they\s+have)[:\s]+(" + num_pattern + ")",
        r"=\s*(" + num_pattern + r")\s*(?:\.\s*)?$",
    ]

    for pat in conclusion_patterns:
        matches = list(re.finditer(pat, text, re.IGNORECASE | re.MULTILINE))
        if matches:
            cand = matches[-1].group(1)
            clean = clean_number_token(cand)
            if clean:
                return clean, "conclusion_phrase", False

    # Strategy 4: Fallback to concluding lines
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if lines:
        for line in reversed(lines[-4:]):
            eq_matches = list(re.finditer(r"=\s*(" + num_pattern + ")", line))
            if eq_matches:
                cand = eq_matches[-1].group(1)
                clean = clean_number_token(cand)
                if clean:
                    return clean, "last_equation_fallback", True

            tokens = list(re.finditer(num_pattern, line))
            if tokens:
                for match in reversed(tokens):
                    cand = match.group(0)
                    clean = clean_number_token(cand)
                    if clean:
                        start, end = match.span()
                        trailing_text = line[end:end+15].lower()
                        duration_units = ["minute", "min", "hour", "hr", "second", "sec", "day", "week", "month", "year"]
                        if any(trailing_text.startswith(u) or trailing_text.startswith(" " + u) for u in duration_units):
                            continue
                        if len(clean) == 4 and clean.startswith(("19", "20")):
                            continue
                        return clean, "last_number_fallback", True

    return None, "extraction_failed", True


def clean_number_token(tok: str) -> Optional[str]:
    """Cleans currency, commas, percentages, and trailing punctuation from a token."""
    if not tok:
        return None
    cleaned = tok.strip().replace("$", "").replace(",", "").rstrip(".%").strip()
    if not cleaned:
        return None
    return cleaned


def normalize_number(s: Optional[str]) -> Optional[Decimal]:
    """Normalizes numerical strings into Decimal for comparison."""
    if s is None:
        return None
    clean = clean_number_token(s)
    if not clean:
        return None
    try:
        if "/" in clean:
            parts = clean.split("/")
            if len(parts) == 2:
                num = Decimal(parts[0].strip())
                den = Decimal(parts[1].strip())
                if den != 0:
                    return Decimal(str(round(float(num / den), 6)))
        return Decimal(clean)
    except InvalidOperation:
        return None


def compare_answers(
    gold: Optional[str], pred: Optional[str], tolerance: float = 1e-6
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Compares extracted gold and predicted answers using numerical equivalence.
    Returns (is_match, normalized_gold_repr, normalized_pred_repr).
    """
    if gold is None or pred is None:
        return False, str(gold) if gold else None, str(pred) if pred else None

    d_gold = normalize_number(gold)
    d_pred = normalize_number(pred)

    if d_gold is not None and d_pred is not None:
        diff = abs(float(d_gold) - float(d_pred))
        is_match = diff <= tolerance
        norm_gold = str(int(d_gold)) if d_gold % 1 == 0 else str(float(d_gold))
        norm_pred = str(int(d_pred)) if d_pred % 1 == 0 else str(float(d_pred))
        return is_match, norm_gold, norm_pred

    s_gold = clean_number_token(gold) or gold.strip().lower()
    s_pred = clean_number_token(pred) or pred.strip().lower()
    return s_gold == s_pred, s_gold, s_pred
