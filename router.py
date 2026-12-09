"""route(): decide which model answers a chat message (Notes/interfaces.md §2).

    from router import route
    route("What is the capital of France?", target_share=0.50)
    -> {"model": "qwen2.5:1.5b", "p_strong_needed": 0.21, "threshold": 0.43,
        "latency_ms": 140.2, "reason": "router"}

What it uses (all from Vishal's training, see Notes/run_log.md):
    artifacts/laya_router/best/              fine-tuned Laya checkpoint (git-ignored, copy it in)
    artifacts/laya_router/calibration.json   temperature fitted on dev
    artifacts/laya_router/thresholds.json    target strong share -> cut-off, fitted on dev
    config/router_question.json              the exact question Laya was trained with
    scripts/router_utils.py                  the same head+tail truncation as training

P(strong needed) is computed EXACTLY like scripts/evaluate_test.py did on the test set:
raw logits for [weak, strong] -> softmax(logits / T) -> take "strong". Same question, same
option order, same truncation. Otherwise the dev thresholds would not mean anything here.

Rules, in order:
    empty message                       -> model None, reason "empty"
    mostly non-Latin letters            -> model None, reason "non_english"  (simple check, see below)
    Laya score >= threshold             -> 7B, else 1.5B; reason "router"
      (message cut to fit Laya)         -> same decision, reason "too_long"
    decision took > 2 s                 -> 7B, reason "fallback"
    Laya crashed                        -> 7B, reason "fallback"

Settings (environment variables):
    ROUTER_DIR      default artifacts/laya_router
    ROUTER_DEVICE   default cpu  (dev laptop: the 6 GB GPU is busy with the 7B model)
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

WEAK, STRONG = "qwen2.5:1.5b", "qwen2.5:7b"
ROUTER_DIR = Path(os.environ.get("ROUTER_DIR", ROOT / "artifacts" / "laya_router"))
DEVICE = os.environ.get("ROUTER_DEVICE", "cpu")
QUESTION_CONFIG = ROOT / "config" / "router_question.json"
TIMEOUT_MS = 2000
# Non-English check: the English checkpoint breaks on other scripts (Notes/06). We only catch
# non-Latin scripts (Hindi, Chinese, Arabic, ...). Spanish/French etc. are NOT caught – limitation.
MIN_LATIN_SHARE = 0.7

_lock = threading.Lock()
_state = None            # loaded once, on first use


def _load():
    """Load checkpoint, tokenizer, temperature, thresholds and question once."""
    global _state
    with _lock:
        if _state is not None:
            return _state
        import laya.train as lt
        import torch
        from router_utils import build_questions_dict, compute_state_token_budget, load_router_question

        for f in ("best", "calibration.json", "thresholds.json"):
            if not (ROUTER_DIR / f).exists():
                raise FileNotFoundError(f"{ROUTER_DIR / f} is missing – copy Vishal's artifacts/laya_router/ folder in")
        model, tok, cfg = lt.load_checkpoint(str(ROUTER_DIR / "best"))
        device = lt.resolve_device(DEVICE)
        model.to(device).eval()
        q_cfg = load_router_question(QUESTION_CONFIG)
        max_len, head_max_len = int(cfg.get("max_len", 512)), int(cfg.get("head_max_len", 192))
        _state = {
            "lt": lt, "torch": torch, "model": model, "tok": tok, "device": device,
            "max_len": max_len, "head_max_len": head_max_len,
            "parallel": lt.uses_parallel_layout(cfg),
            "q_cfg": q_cfg,
            "questions": build_questions_dict(q_cfg, reverse_options=False),   # order: weak, strong
            "budget": compute_state_token_budget(tok, q_cfg, max_len=max_len, head_max_len=head_max_len),
            "temperature": float(json.loads((ROUTER_DIR / "calibration.json").read_text())["temperature"]),
            "thresholds": {float(k): float(v) for k, v in
                           json.loads((ROUTER_DIR / "thresholds.json").read_text()).items()},
        }
        return _state


def warm_up():
    """Load everything now (takes ~20 s on CPU) so the first chat message isn't slow."""
    _load()
    score("hello")


def score(message):
    """(P(strong needed), was_truncated) for one message."""
    import numpy as np
    from router_utils import truncate_message

    s = _load()
    lt, torch = s["lt"], s["torch"]
    text, truncated, _, _ = truncate_message(message, s["tok"], s["budget"])
    row = {"state": text, "questions": s["questions"],
           "expected": {s["q_cfg"]["question_name"]: "weak"}}   # dummy label: items_from_rows needs one
    items, skipped = lt.items_from_rows(s["tok"], [row], s["max_len"], s["head_max_len"])
    if skipped or len(items) != 1:
        raise RuntimeError(f"Laya could not encode the message: {skipped}")
    with torch.inference_mode():
        rec = lt.calibration_records(s["model"], s["tok"], items, s["device"], s["max_len"],
                                     s["head_max_len"], batch_size=1, parallel=s["parallel"])[0]
    logits = np.asarray(rec[1], dtype=np.float64) / s["temperature"]
    p = np.exp(logits - logits.max())
    return float(p[1] / p.sum()), truncated


def threshold_for(target_share):
    """Cut-off for the slider value. The slider only sends 0.10/0.25/0.50/0.75/0.90; anything else -> nearest."""
    th = _load()["thresholds"]
    return th[min(th, key=lambda k: abs(k - float(target_share)))]


def looks_non_english(message):
    letters = [c for c in message if c.isalpha()]
    if not letters:
        return False                     # only digits/symbols ("2+2") -> let the router decide
    latin = sum(c.isascii() or "À" <= c <= "ɏ" for c in letters)
    return latin / len(letters) < MIN_LATIN_SHARE


def route(message: str, target_share: float = 0.50) -> dict:
    start = time.perf_counter()

    def done(model, p, threshold, reason):
        return {"model": model, "p_strong_needed": p, "threshold": threshold,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2), "reason": reason}

    if not message or not message.strip():
        return done(None, 0.0, 0.0, "empty")
    threshold = threshold_for(target_share)        # loads Laya on the first call (not timed below)
    start = time.perf_counter()
    if looks_non_english(message):
        return done(None, 0.0, threshold, "non_english")
    try:
        p, truncated = score(message)
    except Exception:
        return done(STRONG, 0.0, threshold, "fallback")
    if (time.perf_counter() - start) * 1000 > TIMEOUT_MS:
        return done(STRONG, p, threshold, "fallback")
    model = STRONG if p >= threshold else WEAK     # same ">=" as evaluate_router.compute_routed_accuracy
    return done(model, p, threshold, "too_long" if truncated else "router")


if __name__ == "__main__":
    # quick manual check:  python router.py "your message" [target_share]
    msg = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"
    share = float(sys.argv[2]) if len(sys.argv) > 2 else 0.50
    t = time.perf_counter()
    warm_up()
    print(f"loaded in {time.perf_counter() - t:.1f} s")
    print(json.dumps(route(msg, share), indent=2))
