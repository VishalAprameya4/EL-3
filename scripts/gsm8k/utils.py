"""
Shared utilities for GSM8K answer generation and evaluation.
Target Model: qwen2.5:1.5b via Ollama local API.
"""

import json
import logging
import os
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
TARGET_MODEL = "qwen2.5:1.5b"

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


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_URL,
    required_model: str = TARGET_MODEL,
    timeout: float = 10.0,
) -> Tuple[bool, str]:
    """
    Verifies that the Ollama service is reachable and the required model is installed.
    Returns (is_available, status_message).
    """
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(tags_url, timeout=timeout)
        if resp.status_code != 200:
            return False, f"Ollama HTTP {resp.status_code}: {resp.text}"
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        # Check if model name or model prefix matches (e.g. qwen2.5:1.5b or qwen2.5:1.5b-latest)
        model_found = any(m == required_model or m.startswith(f"{required_model}:") for m in models)
        if not model_found:
            return (
                False,
                f"Model '{required_model}' not found in Ollama. Available models: {models}",
            )
        return True, f"Ollama is healthy and model '{required_model}' is available."
    except requests.exceptions.RequestException as e:
        return False, f"Connection to Ollama failed at {tags_url}: {e}"


def call_ollama_chat(
    question: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = TARGET_MODEL,
    temperature: float = 0.0,
    num_predict: int = 512,
    num_ctx: int = 2048,
    keep_alive: str = "60m",
    session: Optional[requests.Session] = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, Any]:
    """
    Sends question to Ollama chat endpoint using deterministic temperature (0.0).
    Reuses persistent HTTP session and pins model in GPU VRAM via keep_alive.
    Returns dict with keys:
        - raw_response: str or None
        - status: 'success' | 'timeout' | 'http_error' | 'connection_error'
        - latency_seconds: float
        - eval_count: int or None
        - tokens_per_second: float or None
        - error_message: str or None
    """
    chat_url = f"{base_url.rstrip('/')}/api/chat"
    messages = list(FEW_SHOT_MESSAGES) + [{"role": "user", "content": question}]

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }

    client = session if session is not None else requests
    last_error = None
    latency = 0.0
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            resp = client.post(chat_url, json=payload, timeout=timeout)
            latency = round(time.time() - t0, 3)

            if resp.status_code == 200:
                data = resp.json()
                raw_text = data.get("message", {}).get("content", "")
                eval_cnt = data.get("eval_count")
                eval_dur = data.get("eval_duration", 0) / 1e9
                tps = round(eval_cnt / eval_dur, 1) if eval_cnt and eval_dur > 0 else None
                return {
                    "raw_response": raw_text,
                    "status": "success",
                    "latency_seconds": latency,
                    "eval_count": eval_cnt,
                    "tokens_per_second": tps,
                    "error_message": None,
                }
            else:
                last_error = f"HTTP {resp.status_code}: {resp.text}"
                logger.warning("Ollama attempt %d/%d failed: %s", attempt, max_retries, last_error)
        except requests.exceptions.Timeout as e:
            latency = round(time.time() - t0, 3)
            last_error = f"Timeout after {timeout}s: {e}"
            logger.warning("Ollama attempt %d/%d timed out", attempt, max_retries)
        except requests.exceptions.RequestException as e:
            latency = round(time.time() - t0, 3)
            last_error = f"Request error: {e}"
            logger.warning("Ollama attempt %d/%d request failed: %s", attempt, max_retries, e)

        if attempt < max_retries:
            time.sleep(retry_delay * attempt)

    # Determine status string
    status = "timeout" if "Timeout" in (last_error or "") else "error"
    return {
        "raw_response": None,
        "status": status,
        "latency_seconds": latency,
        "eval_count": None,
        "tokens_per_second": None,
        "error_message": last_error,
    }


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
    # Strip any trailing remarks or newlines
    first_token = raw_gold.split("\n")[0].strip()
    # Clean commas and currency symbols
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
      3. Explicit concluding phrases: 'final answer is <number>', 'weight is <number>', 'earned <number>'
      4. Fallback: equation result or non-intermediate number in concluding lines.

    Returns:
      (extracted_string, extraction_method, requires_manual_review)
    """
    if not raw_response or not isinstance(raw_response, str):
        return None, "empty_response", True

    text = raw_response.strip()

    # Pattern for number tokens: allows optional negative sign, optional $, commas, decimals, percent
    num_pattern = r"[-+]?\$?\d+(?:,\d{3})*(?:\.\d+)?%?"

    # Strategy 1: #### delimiter (standard GSM8K convention) - take LAST match
    hash_matches = list(re.finditer(r"####\s*([^\n\r]+)", text))
    if hash_matches:
        cand = hash_matches[-1].group(1).strip()
        m = re.search(num_pattern, cand)
        if m:
            clean_cand = clean_number_token(m.group(0))
            if clean_cand:
                return clean_cand, "hash_marker", False

    # Strategy 2: LaTeX \boxed{...} - take LAST match
    boxed_matches = list(re.finditer(r"\\boxed\{([^}]+)\}", text))
    if boxed_matches:
        cand = boxed_matches[-1].group(1).strip()
        cand = re.sub(r"\\text\{([^}]+)\}", r"\1", cand)
        m = re.search(num_pattern, cand)
        if m:
            clean_cand = clean_number_token(m.group(0))
            if clean_cand:
                return clean_cand, "latex_boxed", False

    # Strategy 3: Concluding phrases
    # Priority ordered: explicit declarations > concluding predicates > concluding actions
    phrases = [
        # Explicit final answer declarations
        r"(?:final answer is|final answer:|the answer is|total of|is equal to|equals)\s*[:=]?\s*(" + num_pattern + r")",
        # Concluding predicate: e.g. "So, the final weight of the box of goodies is 16 pounds"
        r"(?:therefore|thus|so|hence|in total|altogether),?\s*(?:the\s+[\w\s]{1,35}?\s+)?(?:is|was|are|were|becomes|became)\s*[:=]?\s*(" + num_pattern + r")",
        # Concluding actions: e.g. "Weng earned $10", "Alexis paid $41", "sold 72 clips"
        r"(?:earned|paid|spent|sold|cost|costs|needs|saving|has|have|had|gets|got)\s*(?:a total of\s*)?(" + num_pattern + r")",
    ]
    for pat in phrases:
        matches = list(re.finditer(pat, text, re.IGNORECASE))
        if matches:
            cand = matches[-1].group(1)
            clean_cand = clean_number_token(cand)
            if clean_cand:
                return clean_cand, "answer_phrase", False

    # Strategy 4: Fallback to concluding lines
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        last_block = " ".join(lines[-2:])

        # Check for equation result at the end: e.g. "... = 72" or "... = $41"
        eq_matches = list(re.finditer(r"=\s*([\$]?-?[\d,]+(?:\.\d+)?%?)", last_block))
        if eq_matches:
            cand = eq_matches[-1].group(1)
            clean_cand = clean_number_token(cand)
            if clean_cand:
                return clean_cand, "equation_result", False

        # Find all numbers in the concluding block
        num_matches = list(re.finditer(num_pattern, last_block))
        if num_matches:
            # Filter out numbers that are followed by duration/time units or year prefixes
            valid_candidates = []
            for m in num_matches:
                val = m.group(0)
                start_idx, end_idx = m.span()
                after = last_block[end_idx:end_idx+20].lower()
                before = last_block[max(0, start_idx-10):start_idx].lower()

                # Check if it's a duration/unit modifier rather than main answer
                is_duration = any(after.strip().startswith(u) for u in ["minute", "hour", "day", "week", "month", "year", "mph"])
                # Check if it's a calendar year like "in 2021"
                is_year = bool(re.search(r"\b(in|during|since|by)\s*$", before) and re.match(r"^(19|20)\d\d$", val))

                if not (is_duration or is_year):
                    valid_candidates.append(val)

            chosen = valid_candidates[-1] if valid_candidates else num_matches[-1].group(0)
            clean_cand = clean_number_token(chosen)
            if clean_cand:
                return clean_cand, "last_number_fallback", True

    return None, "no_number_found", True


def clean_number_token(token: str) -> Optional[str]:
    """Cleans punctuation, markdown, and currency from a numeric token."""
    if not token:
        return None
    s = token.strip().strip("*_`()[]{}:;.")
    s = s.replace("$", "").replace("%", "").replace(",", "").strip()
    return s if s else None


def normalize_number(val: Any) -> Optional[Decimal]:
    """
    Converts a string representation into a normalized Decimal.
    Handles integers, decimals, simple fractions (e.g. 1/2), and scientific notation.
    Returns Decimal or None if unparseable.
    """
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return Decimal(str(val))
    if isinstance(val, Decimal):
        return val

    s = clean_number_token(str(val))
    if not s:
        return None

    # Handle simple fractions
    if "/" in s and not any(c in s for c in " +-*"):
        try:
            num, denom = s.split("/")
            return Decimal(num.strip()) / Decimal(denom.strip())
        except (InvalidOperation, ZeroDivisionError):
            pass

    try:
        return Decimal(s)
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
        # Check numerical equality with tolerance for rounding/float variations
        diff = abs(float(d_gold) - float(d_pred))
        is_match = diff <= tolerance
        # Integer normalization for clean reporting
        norm_gold = str(int(d_gold)) if d_gold % 1 == 0 else str(float(d_gold))
        norm_pred = str(int(d_pred)) if d_pred % 1 == 0 else str(float(d_pred))
        return is_match, norm_gold, norm_pred

    # Fallback to normalized lowercase string equality
    s_gold = clean_number_token(gold) or gold.strip().lower()
    s_pred = clean_number_token(pred) or pred.strip().lower()
    return s_gold == s_pred, s_gold, s_pred


def load_processed_ids(filepath: str) -> Set[str]:
    """Loads existing example_ids from a JSONL file to enable resumability."""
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
                eid = record.get("example_id")
                if eid:
                    processed.add(eid)
            except json.JSONDecodeError:
                continue
    return processed


def append_jsonl_record(filepath: str, record: Dict[str, Any]) -> None:
    """Appends a record to a JSONL file and flushes immediately."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
