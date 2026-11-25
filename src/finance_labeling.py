"""Local Ollama labeling helpers for the Financial PhraseBank pilot."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import time
from typing import Any
import urllib.error
import urllib.request


TARGET_MODEL = "qwen2.5:1.5b"
PROMPT_VERSION = "financial-phrasebank-sentiment-v1"
LABEL_SCHEMA_VERSION = "financial-phrasebank-label-v1"
VALID_SENTIMENTS = frozenset({"positive", "neutral", "negative"})
SYSTEM_PROMPT = "You are a precise financial-news sentiment classifier."
USER_PROMPT_TEMPLATE = (
    "Classify the investor-facing sentiment of this financial news sentence.\n"
    "Return exactly one lowercase word: positive, neutral, or negative.\n"
    "Do not add punctuation, explanation, or any other text.\n\n"
    "Sentence:\n{sentence}"
)
DECODING_OPTIONS = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
    "seed": 42,
    "num_predict": 8,
    "num_ctx": 2048,
    "repeat_penalty": 1.0,
}


def prompt_for_sentence(sentence: str) -> list[dict[str, str]]:
    """Build the fixed prompt sent to Qwen for one source sentence."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(sentence=sentence)},
    ]


def prompt_fingerprint() -> str:
    """Return a fingerprint of every fixed prompt component."""

    import hashlib

    payload = "\n".join((PROMPT_VERSION, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_sentiment(raw_response: str | None) -> str | None:
    """Strictly parse a one-token sentiment response without heuristic repair."""

    if not isinstance(raw_response, str):
        return None
    normalized = raw_response.strip().lower()
    return normalized if normalized in VALID_SENTIMENTS else None


def _json_request(
    url: str,
    *,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        decoded = response.read().decode("utf-8")
    parsed = json.loads(decoded)
    if not isinstance(parsed, dict):
        raise ValueError("Ollama response was not a JSON object")
    return parsed


def get_ollama_model_info(
    base_url: str,
    model: str = TARGET_MODEL,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Verify a local Ollama model and return its reported immutable digest."""

    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = _json_request(tags_url, payload=None, timeout_seconds=timeout_seconds)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, json.JSONDecodeError, ValueError) as error:
        raise RuntimeError(f"Could not query local Ollama at {tags_url}: {error}") from error

    models = response.get("models")
    if not isinstance(models, list):
        raise RuntimeError(f"Ollama tags response from {tags_url} did not contain a models list")
    for candidate in models:
        if isinstance(candidate, dict) and candidate.get("name") == model:
            return {
                "name": model,
                "digest": candidate.get("digest"),
                "size_bytes": candidate.get("size"),
                "modified_at": candidate.get("modified_at"),
            }
    available = [entry.get("name") for entry in models if isinstance(entry, dict)]
    raise RuntimeError(f"Required Ollama model {model!r} is not installed; available: {available}")


def call_ollama_chat(
    *,
    base_url: str,
    model: str,
    sentence: str,
    timeout_seconds: float,
    keep_alive: str,
) -> dict[str, Any]:
    """Call the local Ollama chat endpoint and preserve failure details for audit."""

    payload = {
        "model": model,
        "messages": prompt_for_sentence(sentence),
        "stream": False,
        "keep_alive": keep_alive,
        "options": DECODING_OPTIONS,
    }
    started = time.perf_counter()
    try:
        response = _json_request(
            f"{base_url.rstrip('/')}/api/chat",
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
    except urllib.error.HTTPError as error:
        return {
            "runtime_status": "http_error",
            "raw_response": None,
            "latency_seconds": round(time.perf_counter() - started, 3),
            "eval_count": None,
            "tokens_per_second": None,
            "error_message": f"HTTP {error.code}: {error.reason}",
        }
    except (urllib.error.URLError, TimeoutError, socket.timeout) as error:
        return {
            "runtime_status": "connection_or_timeout_error",
            "raw_response": None,
            "latency_seconds": round(time.perf_counter() - started, 3),
            "eval_count": None,
            "tokens_per_second": None,
            "error_message": str(error),
        }
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        return {
            "runtime_status": "invalid_api_response",
            "raw_response": None,
            "latency_seconds": round(time.perf_counter() - started, 3),
            "eval_count": None,
            "tokens_per_second": None,
            "error_message": str(error),
        }

    latency_seconds = round(time.perf_counter() - started, 3)
    raw_response = response.get("message", {}).get("content")
    if not isinstance(raw_response, str):
        return {
            "runtime_status": "invalid_api_response",
            "raw_response": None,
            "latency_seconds": latency_seconds,
            "eval_count": response.get("eval_count"),
            "tokens_per_second": None,
            "error_message": "Ollama response did not contain message.content text",
        }

    eval_count = response.get("eval_count")
    eval_duration = response.get("eval_duration")
    tokens_per_second = None
    if isinstance(eval_count, int) and isinstance(eval_duration, int) and eval_duration > 0:
        tokens_per_second = round(eval_count / (eval_duration / 1_000_000_000), 2)
    return {
        "runtime_status": "success",
        "raw_response": raw_response,
        "latency_seconds": latency_seconds,
        "eval_count": eval_count,
        "tokens_per_second": tokens_per_second,
        "error_message": None,
    }


def label_record(
    manifest_row: dict[str, Any],
    *,
    model_info: dict[str, Any],
    base_url: str,
    timeout_seconds: float,
    keep_alive: str,
    attempt: int,
) -> dict[str, Any]:
    """Label one manifest row and make the YES/NO target explicit.

    ``laya_input`` intentionally contains only the original sentence.  The
    generated response, gold label, and correctness outcome are stored beside
    it for supervision and audit, never as Laya input features.
    """

    call = call_ollama_chat(
        base_url=base_url,
        model=model_info["name"],
        sentence=manifest_row["sentence"],
        timeout_seconds=timeout_seconds,
        keep_alive=keep_alive,
    )
    raw_response = call["raw_response"]
    parsed_prediction = parse_sentiment(raw_response) if call["runtime_status"] == "success" else None
    parse_status = (
        "parsed"
        if parsed_prediction is not None
        else "malformed"
        if call["runtime_status"] == "success"
        else "not_attempted"
    )
    gold_sentiment = manifest_row["gold_sentiment"]
    if parsed_prediction is None:
        correctness_label = None
        laya_target = None
        outcome = "ungradable"
    elif parsed_prediction == gold_sentiment:
        correctness_label = 1
        laya_target = "YES"
        outcome = "correct"
    else:
        correctness_label = 0
        laya_target = "NO"
        outcome = "wrong"

    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "attempt": attempt,
        "item_id": manifest_row["item_id"],
        "sentence_group_id": manifest_row["sentence_group_id"],
        "split": manifest_row["split"],
        "dataset": manifest_row["dataset"],
        "subset": manifest_row["subset"],
        "sentence": manifest_row["sentence"],
        "laya_input": manifest_row["sentence"],
        "gold_sentiment": gold_sentiment,
        "model_name": model_info["name"],
        "model_digest": model_info.get("digest"),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "decoding": DECODING_OPTIONS,
        "runtime_status": call["runtime_status"],
        "raw_response": raw_response,
        "parsed_prediction": parsed_prediction,
        "parse_status": parse_status,
        "correctness_label": correctness_label,
        "laya_target": laya_target,
        "outcome": outcome,
        "latency_seconds": call["latency_seconds"],
        "eval_count": call["eval_count"],
        "tokens_per_second": call["tokens_per_second"],
        "error_message": call["error_message"],
    }


def sha256_file(path: Path) -> str:
    """Return a stable digest for manifest compatibility checks."""

    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
