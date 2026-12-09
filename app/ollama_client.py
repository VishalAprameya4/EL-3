"""Stream a reply from the local Ollama service using the frozen generation settings."""

import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import requests
from urllib3.exceptions import ReadTimeoutError


WEAK_MODEL = "qwen2.5:1.5b"
STRONG_MODEL = "qwen2.5:7b"
OLLAMA = "http://127.0.0.1:11434"
GENERATION_CONFIG = Path(__file__).resolve().parents[1] / "config" / "generation.json"
# Earlier turns sent to the answer model. num_ctx is 2048 and num_predict is 1024, so the prompt
# (system + history + latest message) must fit in roughly 1000 tokens: about 3000 characters.
HISTORY_CHAR_BUDGET = 2400


class OllamaError(RuntimeError):
    """A local service or setup error with a message safe to show in chat."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@lru_cache(maxsize=1)
def _generation_settings() -> tuple[str, dict]:
    try:
        config = json.loads(GENERATION_CONFIG.read_text(encoding="utf-8"))
        prompt, options = config["system_prompt"], config["ollama_options"]
    except (OSError, ValueError, KeyError, TypeError):
        raise OllamaError("config", "Restore the frozen config/generation.json before sending a message.") from None

    required = {"temperature", "num_ctx", "num_predict"}
    if (
        not isinstance(prompt, str) or not prompt.strip()
        or not isinstance(options, dict) or not required <= options.keys()
    ):
        raise OllamaError("config", "Restore the frozen prompt and options in config/generation.json.")
    return prompt, options


def _session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def _network_error(error: requests.RequestException, started: bool = False) -> OllamaError:
    # Requests can wrap a streamed read timeout in ConnectionError.
    read_timeout = isinstance(error, requests.Timeout) and not isinstance(error, requests.ConnectTimeout)
    if read_timeout or any(isinstance(arg, ReadTimeoutError) for arg in error.args):
        return OllamaError("timeout", "Ollama took too long to respond. Try again.")
    if started:
        return OllamaError("interrupted", "Ollama stopped streaming before the reply finished. Try again.")
    return OllamaError("disconnected", "Ollama is unreachable. Start the Ollama app or run `ollama serve`.")


def _missing_model(model: str) -> OllamaError:
    return OllamaError("missing_model", f"{model} is unavailable. Install it with `ollama pull {model}`.")


def _require_success(response: requests.Response, model: str | None = None) -> None:
    if 200 <= response.status_code < 300:
        return
    if response.status_code == 404 and model:
        raise _missing_model(model)
    if response.status_code in {408, 504}:
        raise OllamaError("timeout", "Ollama took too long to respond. Try again.")
    raise OllamaError("service", f"Ollama returned HTTP {response.status_code}. Check Ollama and try again.")


def check_ollama() -> frozenset[str]:
    """Return the model tags actually reported by the local service."""
    try:
        with _session() as session:
            with session.get(f"{OLLAMA}/api/tags", timeout=0.75, allow_redirects=False) as response:
                _require_success(response)
                models = response.json()["models"]
                if not isinstance(models, list):
                    raise ValueError
                names = set()
                for item in models:
                    if isinstance(item, dict):
                        name = item.get("name") or item.get("model")
                        if isinstance(name, str):
                            names.add(name)
                return frozenset(names)
    except (ValueError, KeyError, TypeError):
        raise OllamaError("service", "Ollama returned an unreadable model list.") from None
    except requests.RequestException as error:
        raise _network_error(error) from None


def build_messages(system: str, message: str, history: list[dict] | None) -> list[dict]:
    """System prompt, then as many of the most recent earlier turns as fit the budget, then the message.

    `history` is a list of {"role": "user" | "assistant", "content": str}, oldest first. Turns are
    dropped from the oldest end, so the kept history always ends with the newest exchange.
    """
    kept: list[dict] = []
    used = len(message)
    for item in reversed(history or []):
        used += len(item["content"])
        if used > HISTORY_CHAR_BUDGET:
            break
        kept.append({"role": item["role"], "content": item["content"]})
    kept.reverse()
    return [{"role": "system", "content": system}, *kept, {"role": "user", "content": message}]


def stream_reply(message: str, model: str, metadata: dict | None = None,
                 history: list[dict] | None = None) -> Iterator[str]:
    """Yield reply text and record terminal timing and stop reason when available."""
    if model not in (WEAK_MODEL, STRONG_MODEL):
        raise OllamaError("config", "The router returned a model outside the agreed Qwen pair.")
    prompt, options = _generation_settings()
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": "30m",
        "options": options,
        "messages": build_messages(prompt, message, history),
    }
    if metadata is not None:
        metadata["max_output_tokens"] = options["num_predict"]

    started = False
    try:
        with _session() as session:
            with session.post(
                f"{OLLAMA}/api/chat", json=payload, stream=True,
                timeout=(5, 120), allow_redirects=False,
            ) as response:
                _require_success(response, model)
                started = True
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError
                    if error := event.get("error"):
                        if isinstance(error, str) and "model" in error.lower() and "not found" in error.lower():
                            raise _missing_model(model)
                        raise OllamaError("interrupted", "Ollama reported an error while streaming. Try again.")
                    content = event.get("message", {})
                    if not isinstance(content, dict) or not isinstance(text := content.get("content", ""), str):
                        raise ValueError
                    if text:
                        yield text
                    if event.get("done") is True:
                        if metadata is not None:
                            if isinstance(reason := event.get("done_reason"), str):
                                metadata["done_reason"] = reason
                            if type(duration := event.get("total_duration")) is int and duration >= 0:
                                metadata["answer_seconds"] = duration / 1_000_000_000
                        return
    except (ValueError, TypeError):
        raise OllamaError("interrupted", "Ollama sent an unreadable reply. Try again.") from None
    except requests.RequestException as error:
        raise _network_error(error, started) from None
    raise OllamaError("interrupted", "Ollama stopped streaming before the reply finished. Try again.")
