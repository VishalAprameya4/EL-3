"""Tests for router.py's decision rules, with a FAKE Laya (no checkpoint needed).

Run:  python tests/test_router.py
The real model is checked by hand:  python router.py "some message"
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import router  # noqa: E402

FAKE_THRESHOLDS = {0.10: 0.8, 0.25: 0.6, 0.50: 0.4, 0.75: 0.25, 0.90: 0.1}


def fake(p, truncated=False, delay=0.0, crash=False):
    router._state = {"thresholds": FAKE_THRESHOLDS}

    def score(message):
        if crash:
            raise RuntimeError("boom")
        time.sleep(delay)
        return p, truncated
    router.score = score


def test_empty():
    fake(0.5)
    assert router.route("   ")["reason"] == "empty"
    assert router.route("")["model"] is None


def test_low_score_goes_weak():
    fake(0.3)
    r = router.route("What is 2+2?", 0.50)
    assert (r["model"], r["reason"], r["threshold"]) == (router.WEAK, "router", 0.4)


def test_high_score_goes_strong():
    fake(0.45)
    assert router.route("hard maths", 0.50)["model"] == router.STRONG


def test_score_equal_to_threshold_goes_strong():
    fake(0.4)
    assert router.route("x", 0.50)["model"] == router.STRONG


def test_slider_changes_decision():
    fake(0.3)
    assert router.route("q", 0.25)["model"] == router.WEAK     # threshold 0.6
    assert router.route("q", 0.75)["model"] == router.STRONG   # threshold 0.25


def test_unknown_share_uses_nearest():
    fake(0.3)
    assert router.route("q", 0.49)["threshold"] == 0.4


def test_too_long_keeps_decision():
    fake(0.9, truncated=True)
    r = router.route("long " * 1000)
    assert (r["model"], r["reason"]) == (router.STRONG, "too_long")


def test_non_english_script():
    fake(0.3)
    assert router.route("भारत की राजधानी क्या है?")["reason"] == "non_english"
    assert router.route("中国的首都是哪里？")["model"] is None


def test_english_with_symbols_and_accents_is_english():
    fake(0.3)
    assert router.route("Solve $x^2 = 4$, café ±3")["reason"] == "router"
    assert router.route("2+2=?")["reason"] == "router"


def test_crash_falls_back_to_strong():
    fake(0.3, crash=True)
    r = router.route("q")
    assert (r["model"], r["reason"]) == (router.STRONG, "fallback")


def test_slow_falls_back_to_strong():
    fake(0.1, delay=2.1)
    r = router.route("q")
    assert (r["model"], r["reason"]) == (router.STRONG, "fallback")


def test_output_shape():
    fake(0.3)
    r = router.route("q")
    assert set(r) == {"model", "p_strong_needed", "threshold", "latency_ms", "reason"}
    assert all(isinstance(r[k], float) for k in ("p_strong_needed", "threshold", "latency_ms"))


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError:
            failed += 1
            print(f"FAIL  {name}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
