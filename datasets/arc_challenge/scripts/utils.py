"""
Utilities for ARC-Challenge multiple-choice science question processing,
Ollama prompt construction, answer extraction, and evaluation for Laya Router.
"""

import json
import logging
import os
import re
import sys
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
    call_ollama_chat,
    check_ollama_status,
    create_http_session,
)

logger = logging.getLogger(__name__)

NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
VALID_CHOICES = {"A", "B", "C", "D", "E"}

# Few-shot demonstration instructing model to solve step-by-step and end with #### <choice_letter>
ARC_FEW_SHOT_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a helpful science assistant. Answer the multiple-choice science question. "
            "Think step-by-step. On the very last line of your response, output your final answer choice "
            "prefixed with '#### ' (for example: '#### B')."
        ),
    },
    {
        "role": "user",
        "content": (
            "Question: An astronomer observes that a planet revolves around the sun. What keeps the planet in orbit?\n"
            "A. magnetism\n"
            "B. gravity\n"
            "C. electricity\n"
            "D. friction"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Gravity is the gravitational force of attraction exerted by the Sun that keeps planets in stable orbit.\n"
            "#### B"
        ),
    },
]


def canonicalize_choice_label(raw_label: str) -> str:
    """
    Normalizes numeric choice labels ('1', '2', '3', '4', '5') to uppercase letters ('A', 'B', 'C', 'D', 'E').
    Leaves standard letters ('A', 'B', 'C', 'D', 'E') intact.
    """
    if not raw_label:
        return ""
    clean = str(raw_label).strip().strip("().:").upper()
    return NUM_TO_LETTER.get(clean, clean)


def parse_raw_choices(raw_choices: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Parses Hugging Face ARC choices dictionary:
    {'text': ['mag', 'grav', ...], 'label': ['A', 'B', ...]}
    into a standardized list of dicts:
    [{'label': 'A', 'text': 'mag', 'original_label': 'A', 'index': 0}, ...]
    """
    labels = raw_choices.get("label", [])
    texts = raw_choices.get("text", [])
    standardized = []
    for idx, (lbl, txt) in enumerate(zip(labels, texts)):
        canon_label = canonicalize_choice_label(lbl)
        standardized.append({
            "label": canon_label,
            "original_label": str(lbl),
            "text": str(txt).strip(),
            "index": idx,
        })
    return standardized


def format_question_prompt(question_text: str, choices: List[Dict[str, Any]]) -> str:
    """Formats question and its standardized choices into a readable prompt."""
    prompt_lines = [f"Question: {question_text.strip()}"]
    for c in choices:
        prompt_lines.append(f"{c['label']}. {c['text']}")
    return "\n".join(prompt_lines)


def build_messages(question_prompt: str) -> List[Dict[str, str]]:
    """Combines system/few-shot demonstration with the user's question."""
    messages = list(ARC_FEW_SHOT_MESSAGES)
    messages.append({"role": "user", "content": question_prompt})
    return messages


def extract_predicted_choice(
    raw_response: Optional[str],
    choices: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[str], str, bool]:
    """
    Deterministic answer choice extraction from model response text.
    Strategies:
      1. '#### <choice_letter>' (takes last occurrence)
      2. LaTeX '\\boxed{<choice_letter>}' (takes last occurrence)
      3. Explicit conclusion patterns: 'the correct answer is (B)', 'choice B', etc.
      4. Standalone choice letter on the final line
      5. Fallback: match verbatim choice text in conclusion lines

    Returns:
      (extracted_choice_letter, extraction_method, requires_manual_review)
    """
    if not raw_response or not isinstance(raw_response, str):
        return None, "empty_response", True

    text = raw_response.strip()

    # Strategy 1: #### delimiter
    hash_matches = list(re.finditer(r"####\s*([^\n\r]+)", text))
    if hash_matches:
        cand_str = hash_matches[-1].group(1).strip()
        m = re.search(r"\b([A-E1-5])\b", cand_str, re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            return canonicalize_choice_label(cand), "hash_delimiter", False

    # Strategy 2: LaTeX \boxed{...}
    boxed_matches = list(re.finditer(r"\\boxed\{([^}]+)\}", text))
    if boxed_matches:
        cand_str = boxed_matches[-1].group(1).strip()
        m = re.search(r"\b([A-E1-5])\b", cand_str, re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            return canonicalize_choice_label(cand), "latex_boxed", False

    # Strategy 3: Explicit conclusion phrases
    conclusion_patterns = [
        r"(?:the\s+)?correct\s+answer\s+is\s*[:\s]*[\(\[]?([A-E1-5])[\)\]]?",
        r"(?:the\s+)?correct\s+choice\s+is\s*[:\s]*[\(\[]?([A-E1-5])[\)\]]?",
        r"(?:the\s+)?final\s+answer\s+is\s*[:\s]*[\(\[]?([A-E1-5])[\)\]]?",
        r"(?:the\s+)?answer\s+is\s*[:\s]*[\(\[]?([A-E1-5])[\)\]]?",
        r"(?:select|choose|choice|option)\s*[:\s]*[\(\[]?([A-E1-5])[\)\]]?",
        r"(?:therefore|thus|hence)[,\s]+(?:it\s+is\s+)?[\(\[]?([A-E1-5])[\)\]]?",
    ]
    for pat in conclusion_patterns:
        matches = list(re.finditer(pat, text, re.IGNORECASE))
        if matches:
            cand = matches[-1].group(1).upper()
            return canonicalize_choice_label(cand), "conclusion_phrase", False

    # Strategy 4: Standalone choice letter on the final non-empty line
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if lines:
        last_line = lines[-1]
        m = re.match(r"^[\(\[\{]?([A-E1-5])[\)\]\}]?\.?$", last_line, re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            return canonicalize_choice_label(cand), "last_line_standalone", False

    # Strategy 5: Match against choice texts if provided
    if choices and lines:
        last_chunk = " ".join(lines[-2:]).lower()
        matched_choices = []
        for c in choices:
            txt = c.get("text", "").lower().strip()
            if txt and len(txt) > 3 and txt in last_chunk:
                matched_choices.append(c["label"])
        if len(matched_choices) == 1:
            return matched_choices[0], "choice_text_match", True

    return None, "no_choice_found", True


def evaluate_arc_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates a generated ARC record against the gold choice.
    Assigns correctness_label: 1 (match), 0 (mismatch), or None (failure/unparseable).
    """
    eval_rec = dict(record)

    gen_status = eval_rec.get("generation_status", "unknown")
    raw_response = eval_rec.get("raw_model_response")
    gold_choice = eval_rec.get("canonical_gold_choice")

    if gen_status != "success" or not raw_response:
        eval_rec.update({
            "extracted_predicted_choice": None,
            "extraction_method": "generation_failed",
            "correctness_label": None,
            "evaluation_status": "generation_failed",
            "requires_manual_review": True,
        })
        return eval_rec

    if not gold_choice:
        eval_rec.update({
            "extracted_predicted_choice": None,
            "extraction_method": "gold_missing",
            "correctness_label": None,
            "evaluation_status": "gold_missing",
            "requires_manual_review": True,
        })
        return eval_rec

    choices = eval_rec.get("choices", [])
    pred_choice, method, is_ambiguous = extract_predicted_choice(raw_response, choices=choices)

    if pred_choice is None:
        eval_rec.update({
            "extracted_predicted_choice": None,
            "extraction_method": method,
            "correctness_label": None,
            "evaluation_status": "parse_failed",
            "requires_manual_review": True,
        })
        return eval_rec

    is_match = (pred_choice == gold_choice)
    eval_rec.update({
        "extracted_predicted_choice": pred_choice,
        "extraction_method": method,
        "correctness_label": 1 if is_match else 0,
        "evaluation_status": "correct" if is_match else "incorrect",
        "requires_manual_review": is_ambiguous,
    })
    return eval_rec
