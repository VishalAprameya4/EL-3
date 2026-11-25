"""The finance-specific Boolean task given to Laya before Qwen generation."""

from __future__ import annotations

from typing import Any


QUESTION_ID = "qwen_finance_sentiment_correct"
QUESTION = {
    QUESTION_ID: {
        "type": "noul",
        "instructions": (
            "Will the default Qwen2.5-1.5B-Instruct correctly classify the "
            "investor-facing sentiment of this financial news sentence?"
        ),
        "criteria": {
            "false": "Qwen2.5-1.5B-Instruct will classify the sentence incorrectly.",
            "true": "Qwen2.5-1.5B-Instruct will classify the sentence correctly.",
        },
    }
}


def to_laya_training_row(label_record: dict[str, Any]) -> dict[str, Any]:
    """Convert one graded Qwen outcome to Laya's documented JSONL schema.

    The state contains precisely the source sentence available before Qwen is
    called.  Gold sentiment, Qwen output, and the correctness outcome appear
    only in the ``expected`` supervision field or remain in the source label
    file; they are not part of the state Laya will receive at inference.
    """

    if label_record.get("split") == "test":
        raise ValueError("The held-out test split cannot be exported for finance gate training")
    if label_record.get("runtime_status") != "success":
        raise ValueError("Only successful Ollama calls can be exported for Laya training")
    if label_record.get("parse_status") != "parsed":
        raise ValueError("Only parsed Qwen labels can be exported for Laya training")
    correctness_label = label_record.get("correctness_label")
    if correctness_label not in (0, 1):
        raise ValueError("Laya training requires a binary correctness label")
    sentence = label_record.get("laya_input")
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("Laya training requires a non-empty pre-generation sentence input")

    return {
        "state": sentence,
        "questions": QUESTION,
        "expected": {QUESTION_ID: bool(correctness_label)},
    }
