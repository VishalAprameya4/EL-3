"""Load and check the team router without substituting an uncalibrated model."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from math import inf, isfinite
from numbers import Real
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
WEAK_MODEL = "qwen2.5:1.5b"
STRONG_MODEL = "qwen2.5:7b"
MODELS_BY_REASON = {
    "router": (WEAK_MODEL, STRONG_MODEL),
    "too_long": (WEAK_MODEL, STRONG_MODEL),
    "fallback": (STRONG_MODEL,),
    "empty": (None,),
    "non_english": (None,),
}


class RouterUnavailableError(RuntimeError):
    """The local Laya router needs installation or repair."""


@cache
def _load_router() -> tuple[Callable[..., dict] | None, str | None]:
    if not (ROOT / "router.py").is_file():
        return None, "Add the team’s router.py and calibrated Laya files, then restart the app."
    repo_path = str(ROOT)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    try:
        handler = getattr(import_module("router"), "route", None)
    except Exception:
        return None, (
            "The Laya router could not load. Check its local dependencies and "
            "calibration files, then restart the app."
        )
    if not callable(handler):
        return None, "The local router.py must provide route(message, target_share)."
    return handler, None


def router_issue() -> str | None:
    """Return a setup message if the team router cannot be imported."""
    return _load_router()[1]


def router_available() -> bool:
    return router_issue() is None


def _valid_number(value, upper_bound=inf) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and 0 <= value <= upper_bound
        and isfinite(value)
    )


def route(message: str, target_share: float = 0.50) -> dict:
    """Pass the latest message and target share to the team's Laya router."""
    started = perf_counter()
    if not message.strip():
        return {
            "model": None,
            "p_strong_needed": None,
            "threshold": None,
            "latency_ms": (perf_counter() - started) * 1_000,
            "reason": "empty",
        }

    handler, issue = _load_router()
    if handler is None:
        raise RouterUnavailableError(issue)
    started = perf_counter()
    try:
        result = handler(message, target_share)
    except (FileNotFoundError, ImportError) as error:
        raise RouterUnavailableError(
            "The Laya router is missing a local dependency, checkpoint, or calibration file."
        ) from error
    except Exception:
        return {
            "model": STRONG_MODEL,
            "p_strong_needed": None,
            "threshold": None,
            "latency_ms": (perf_counter() - started) * 1_000,
            "reason": "fallback",
        }

    if not isinstance(result, dict):
        raise RouterUnavailableError("The Laya router returned an unreadable routing decision.")
    reason = result.get("reason")
    model = result.get("model")
    score = result.get("p_strong_needed")
    threshold = result.get("threshold")
    latency = result.get("latency_ms")
    if (
        not isinstance(reason, str)
        or "model" not in result
        or (model is not None and not isinstance(model, str))
        or model not in MODELS_BY_REASON.get(reason, ())
        or not _valid_number(score, 1)
        or not _valid_number(threshold, 1)
        or not _valid_number(latency)
    ):
        raise RouterUnavailableError("The Laya router returned a decision outside the agreed interface.")
    return {
        "model": model,
        "p_strong_needed": float(score),
        "threshold": float(threshold),
        "latency_ms": float(latency),
        "reason": reason,
    }
