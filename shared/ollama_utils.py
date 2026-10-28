"""
Shared Ollama client utilities for Laya Router evaluation pipelines.
Supports deterministic generation (temperature: 0.0), persistent HTTP sessions,
GPU keep-alive pinning, and robust error handling.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
TARGET_MODEL = "qwen2.5:1.5b"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 512
DEFAULT_KEEP_ALIVE = "60m"
DEFAULT_REQUEST_TIMEOUT = 60.0
DEFAULT_NUM_CTX = 2048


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
        model_found = any(m == required_model or m.startswith(f"{required_model}:") for m in models)
        if not model_found:
            return (
                False,
                f"Model '{required_model}' not found in Ollama. Available models: {models}",
            )
        return True, f"Ollama is healthy and model '{required_model}' is available."
    except requests.exceptions.RequestException as e:
        return False, f"Connection to Ollama failed at {tags_url}: {e}"


def create_http_session(
    pool_connections: int = 10,
    pool_maxsize: int = 10,
    max_retries: int = 3,
    backoff_factor: float = 0.5,
) -> requests.Session:
    """
    Creates a requests.Session with connection pooling and transient retry configuration.
    """
    session = requests.Session()
    retry_strategy = Retry(
        total=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=[502, 503, 504],
        allowed_methods=["POST", "GET"],
    )
    adapter = HTTPAdapter(
        pool_connections=pool_connections,
        pool_maxsize=pool_maxsize,
        max_retries=retry_strategy,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def call_ollama_chat(
    messages: List[Dict[str, str]],
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = TARGET_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    num_predict: int = DEFAULT_MAX_TOKENS,
    num_ctx: int = DEFAULT_NUM_CTX,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Dict[str, Any]:
    """
    Sends chat completion request to Ollama with deterministic settings.
    Returns dict with keys:
        - raw_response: str or None
        - status: 'success' | 'timeout' | 'http_error' | 'connection_error'
        - latency_seconds: float
        - eval_count: int or None
        - tokens_per_second: float or None
        - error_message: str or None
    """
    chat_url = f"{base_url.rstrip('/')}/api/chat"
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

    status = "timeout" if "Timeout" in (last_error or "") else "error"
    return {
        "raw_response": None,
        "status": status,
        "latency_seconds": latency,
        "eval_count": None,
        "tokens_per_second": None,
        "error_message": last_error,
    }
