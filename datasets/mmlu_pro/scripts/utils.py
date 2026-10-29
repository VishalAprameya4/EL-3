"""
Utilities for MMLU-Pro multiple-choice reasoning dataset:
Choice canonicalization, prompt construction, answer extraction,
Ollama API integration, and evaluation for Laya Router.
"""

import json
import logging
import os
import re
import sys
import time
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

CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
VALID_CHOICES_SET = set(CHOICE_LETTERS)

# Few-shot demonstration instructing model to solve step-by-step and end with ANSWER: <letter>
MMLU_PRO_FEW_SHOT_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are an expert multidisciplinary assistant. Answer the multiple-choice question "
            "by selecting exactly one option from the choices provided.\n"
            "Think step-by-step to arrive at the solution.\n"
            "On the very last line of your response, output your final answer choice in the format:\n"
            "ANSWER: <letter>\n"
            "(For example: 'ANSWER: C')"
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
            "ANSWER: B"
        ),
    },
]


def parse_raw_options(raw_options: List[str]) -> List[Dict[str, Any]]:
    """
    Transforms raw option strings into standardized choice dictionaries:
    [{"label": "A", "text": "...", "index": 0}, ...]
    """
    choices = []
    for idx, opt in enumerate(raw_options):
        letter = CHOICE_LETTERS[idx] if idx < len(CHOICE_LETTERS) else f"OPT_{idx}"
        choices.append({
            "label": letter,
            "text": str(opt).strip(),
            "index": idx,
        })
    return choices


def format_question_prompt(question: str, choices: List[Dict[str, Any]]) -> str:
    """
    Formats the question and all options (A-J) into a clean, structured prompt block.
    """
    lines = [f"Question: {question.strip()}"]
    for c in choices:
        lines.append(f"{c['label']}. {c['text']}")
    return "\n".join(lines)


def build_messages(question_prompt: str) -> List[Dict[str, str]]:
    """
    Builds an independent conversation message list for an MMLU-Pro question.
    Guarantees no state or conversation history leaks across questions.
    """
    return list(MMLU_PRO_FEW_SHOT_MESSAGES) + [{"role": "user", "content": question_prompt}]


def extract_predicted_choice(
    raw_response: Optional[str],
    choices: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[str], str, bool]:
    """
    Extracts the predicted multiple-choice letter ('A' through 'J')
    from model response text using a tiered strategy.

    Safeguards:
      - Never performs unanchored regex searches for 'A' or 'I' (avoids common English word false positives).
      - Checks against valid choices present in the specific question.
      - Flags contradictory or ambiguous cases with label = null and manual review.

    Strategies:
      1. Explicit 'ANSWER: <letter>' or '#### <letter>' (takes last occurrence)
      2. LaTeX '\\boxed{<letter>}' (takes last occurrence)
      3. Concluding phrases in the final lines ('option C is correct')
      4. Standalone choice letter on the concluding line
      5. Text-match fallback if model outputs verbatim option text

    Returns:
      (extracted_choice_letter, extraction_method, requires_manual_review)
    """
    if not raw_response or not isinstance(raw_response, str):
        return None, "empty_response", True

    text = raw_response.strip()

    valid_labels = set(CHOICE_LETTERS)
    if choices:
        valid_labels = {c["label"] for c in choices if c.get("label")}

    # Strategy 1: Explicit answer marker: ANSWER: <letter> or #### <letter>
    marker_patterns = [
        r"(?:ANSWER|FINAL ANSWER|THE ANSWER IS)\s*:\s*[\(\[\{]?([A-Ja-j])[\)\]\}]?(?:\.|$|\s)",
        r"####\s*[\(\[\{]?([A-Ja-j])[\)\]\}]?(?:\.|$|\s)",
    ]
    for pat in marker_patterns:
        matches = list(re.finditer(pat, text, re.IGNORECASE))
        if matches:
            cand = matches[-1].group(1).upper()
            if cand in valid_labels:
                return cand, "explicit_marker", False

    # Strategy 2: LaTeX \boxed{<letter>}
    boxed_matches = list(re.finditer(r"\\boxed\{[\(\[\{]?([A-Ja-j])[\)\]\}]?\}", text, re.IGNORECASE))
    if boxed_matches:
        cand = boxed_matches[-1].group(1).upper()
        if cand in valid_labels:
            return cand, "latex_boxed", False

    # Strategy 3: Concluding phrases in the final 4 lines
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if lines:
        conclusion_chunk = "\n".join(lines[-4:])
        phrase_patterns = [
            r"(?:the\s+)?correct\s+(?:choice|option|answer)\s+is\s*[:\s]*[\(\[]?([A-Ja-j])[\)\]]?(?:\.|$|\s)",
            r"(?:choose|select|pick)\s+(?:option|choice)?\s*[\(\[]?([A-Ja-j])[\)\]]?(?:\.|$|\s)",
            r"(?:option|choice)\s+([A-Ja-j])\s+is\s+(?:the\s+)?(?:correct|best|right)",
            r"(?:therefore|thus|hence)[,\s]+(?:the\s+answer\s+is\s+)?[\(\[]?([A-Ja-j])[\)\]]?(?:\.|$|\s)",
        ]
        for pat in phrase_patterns:
            matches = list(re.finditer(pat, conclusion_chunk, re.IGNORECASE))
            if matches:
                cand = matches[-1].group(1).upper()
                if cand in valid_labels:
                    return cand, "conclusion_phrase", False

    # Strategy 4: Standalone single option letter on the very last line
    if lines:
        last_line = lines[-1].strip()
        m = re.match(r"^[\(\[\{]?([A-Ja-j])[\)\]\}]?\.?$", last_line, re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            if cand in valid_labels:
                return cand, "last_line_standalone", False

    # Strategy 5: Verbatim option text matching in final chunk
    if choices and lines:
        conclusion_chunk_lower = " ".join(lines[-3:]).lower()
        matched_candidates = []
        for c in choices:
            opt_text = c.get("text", "").strip().lower()
            if len(opt_text) >= 5 and opt_text in conclusion_chunk_lower:
                matched_candidates.append(c["label"])

        if len(matched_candidates) == 1:
            cand = matched_candidates[0]
            if cand in valid_labels:
                return cand, "verbatim_text_match", True

    return None, "no_choice_found", True


def evaluate_mmlu_pro_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluates a generated MMLU-Pro record against the official gold answer.
    Assigns:
      - correctness_label: 1 (match), 0 (mismatch), None (parse or generation failure)
      - evaluation_status: 'correct', 'incorrect', 'parse_failed', 'generation_failed', 'gold_missing'
      - requires_manual_review: True on fallback parsing or failures
    """
    eval_rec = dict(record)

    gen_status = eval_rec.get("generation_status", "unknown")
    raw_response = eval_rec.get("raw_model_response")
    gold_answer = eval_rec.get("canonical_gold_choice") or eval_rec.get("gold_answer") or eval_rec.get("answer")

    if gen_status != "success" or not raw_response:
        eval_rec.update({
            "extracted_predicted_choice": None,
            "extraction_method": "generation_failed",
            "correctness_label": None,
            "evaluation_status": "generation_failed",
            "requires_manual_review": True,
        })
        return eval_rec

    if not gold_answer or str(gold_answer).upper() not in VALID_CHOICES_SET:
        eval_rec.update({
            "extracted_predicted_choice": None,
            "extraction_method": "gold_missing_or_invalid",
            "correctness_label": None,
            "evaluation_status": "gold_missing",
            "requires_manual_review": True,
        })
        return eval_rec

    canonical_gold = str(gold_answer).strip().upper()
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

    is_match = (pred_choice == canonical_gold)
    eval_rec.update({
        "extracted_predicted_choice": pred_choice,
        "extraction_method": method,
        "canonical_gold_answer": canonical_gold,
        "correctness_label": 1 if is_match else 0,
        "evaluation_status": "correct" if is_match else "incorrect",
        "requires_manual_review": is_ambiguous,
    })
    return eval_rec
