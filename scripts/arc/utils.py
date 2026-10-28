"""
Utilities for ARC-Challenge multiple-choice science question processing,
Ollama prompt construction, answer extraction, and evaluation for Laya Router.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
TARGET_MODEL = "qwen2.5:1.5b"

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


def parse_raw_choices(raw_choices: Dict[str, List[str]]) -> List[Dict[str, str]]:
    """
    Converts raw HuggingFace choices dict:
      {'label': ['A', 'B', 'C', 'D'], 'text': ['dry palms', 'wet palms', ...]}
    into a standardized list of choice objects:
      [{'label': 'A', 'text': 'dry palms', 'original_label': 'A'}, ...]
    """
    labels = raw_choices.get("label", [])
    texts = raw_choices.get("text", [])
    standardized = []
    for lbl, txt in zip(labels, texts):
        c_label = canonicalize_choice_label(lbl)
        standardized.append({
            "label": c_label,
            "text": str(txt).strip(),
            "original_label": str(lbl).strip(),
        })
    return standardized


def format_question_prompt(question: str, choices: List[Dict[str, str]]) -> str:
    """
    Formats question and multiple-choice options into a clean, unambiguous prompt block.
    """
    lines = [f"Question: {question.strip()}"]
    for c in choices:
        lines.append(f"{c['label']}. {c['text']}")
    return "\n".join(lines)


def build_messages(question_prompt: str) -> List[Dict[str, str]]:
    """
    Builds an independent conversation message list for an ARC question.
    Guarantees no state or conversation history leaks across questions.
    """
    return list(ARC_FEW_SHOT_MESSAGES) + [{"role": "user", "content": question_prompt}]


def extract_predicted_choice(
    raw_response: Optional[str],
    choices: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Optional[str], str, bool]:
    """
    Extracts the predicted multiple-choice letter ('A', 'B', 'C', 'D', 'E')
    from model response text using a tiered strategy.

    Strategies:
      1. Explicit '#### <choice>' (takes last occurrence)
      2. LaTeX '\\boxed{<choice>}' (takes last occurrence)
      3. Explicit phrase: 'the correct answer is (B)', 'choice B', etc.
      4. Concluding standalone choice line: 'Therefore, the answer is B.' or lone 'B'
      5. Text-match fallback: model concludes with verbatim option text

    Returns:
      (canonical_choice_letter, extraction_method, requires_manual_review)
    """
    if not raw_response or not isinstance(raw_response, str):
        return None, "empty_response", True

    text = raw_response.strip()

    # Strategy 1: Explicit #### marker (takes LAST occurrence)
    hash_matches = list(re.finditer(r"####\s*\(?([A-E1-5])\)?(?:\.|\b|$)", text, re.IGNORECASE))
    if hash_matches:
        cand = hash_matches[-1].group(1).upper()
        return canonicalize_choice_label(cand), "hash_marker", False

    # Strategy 2: LaTeX \boxed{...} (takes LAST occurrence)
    boxed_matches = list(re.finditer(r"\\boxed\{\s*\(?([A-E1-5])\)?\s*\}", text, re.IGNORECASE))
    if boxed_matches:
        cand = boxed_matches[-1].group(1).upper()
        return canonicalize_choice_label(cand), "latex_boxed", False

    # Strategy 3: Concluding phrases
    phrase_patterns = [
        r"(?:final answer is|the answer is|correct answer is|correct option is|correct choice is|best answer is)\s*[:=]?\s*\(?([A-E1-5])\)?(?:\.|\b|$)",
        r"(?:option|choice)\s*\(?([A-E1-5])\)?\s*(?:is correct|is the answer|is right)",
        r"(?:therefore|thus|so|hence),?\s*(?:the\s+answer\s+is\s+)?\(?([A-E1-5])\)?(?:\.|$)",
    ]
    for pat in phrase_patterns:
        matches = list(re.finditer(pat, text, re.IGNORECASE))
        if matches:
            cand = matches[-1].group(1).upper()
            return canonicalize_choice_label(cand), "answer_phrase", False

    # Strategy 4: Last line inspection
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        last_line = lines[-1]
        # Match lone choice letter or letter wrapped in parens/punctuation
        m = re.match(r"^[\(\[\{]?([A-E1-5])[\)\]\}]?\.?$", last_line, re.IGNORECASE)
        if m:
            cand = m.group(1).upper()
            return canonicalize_choice_label(cand), "last_line_standalone", False

    # Strategy 5: Match against choice texts if provided
    if choices and lines:
        last_chunk = " ".join(lines[-2:]).lower()
        # Check if any choice text appears verbatim in the conclusion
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

    # If generation failed, do NOT mark as 0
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
