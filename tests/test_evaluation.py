"""Tests for evaluation, temperature calibration, thresholds, and flip-test using synthetic dev inputs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from evaluate_router import (  # noqa: E402
    compute_thresholds,
    evaluate_logits,
    evaluate_predictions,
)


def test_thresholds_monotonic_and_shares():
    p = [i / 100.0 for i in range(1, 101)]
    t = compute_thresholds(p)
    assert list(t.keys()) == ["0.10", "0.25", "0.50", "0.75", "0.90"]
    assert t["0.10"] > t["0.25"] > t["0.50"] > t["0.75"] > t["0.90"]


def test_evaluate_predictions_synthetic_dev():
    # 40 synthetic dev items: 20 weak-sufficient (y=0), 20 strong-needed (y=1)
    y = [0] * 20 + [1] * 20
    weak_correct = [1] * 20 + [0] * 20
    strong_correct = [1] * 40
    p_raw = [0.15 + 0.01 * i for i in range(20)] + [0.65 + 0.015 * i for i in range(20)]
    p_flip = list(p_raw)
    p_flip[0] = 0.90  # 1 flipped decision at 50% threshold

    res = evaluate_predictions(p_raw, y, weak_correct, strong_correct, p_strong_flipped_raw=p_flip)
    assert res["n_dev"] == 40
    assert res["collapsed"] is False
    assert res["classification"]["auroc"] > 0.95
    assert res["calibration"]["temperature"] > 0.0
    assert res["routed_system"]["0.50"]["routed_accuracy"] == 1.0
    assert res["flip_test"]["n_flipped"] == 1
    assert res["flip_test"]["n_total"] == 40


def test_collapse_detection():
    y = [0] * 30 + [1] * 10
    weak_correct = [1] * 30 + [0] * 10
    strong_correct = [1] * 40
    p_raw = [0.10] * 40  # constant predictions -> collapsed
    res = evaluate_predictions(p_raw, y, weak_correct, strong_correct)
    assert res["collapsed"] is True


def test_evaluate_logits_large_margins_distinct_thresholds():
    import numpy as np

    y = [0] * 25 + [1] * 15
    weak_correct = [1] * 25 + [0] * 15
    strong_correct = [1] * 40
    diffs = np.linspace(-25.0, 20.0, 40)
    logits = np.stack([np.zeros_like(diffs), diffs], axis=1)
    res = evaluate_logits(logits, y, weak_correct, strong_correct, logits_flipped_raw=logits)
    vals = list(res["thresholds"].values())
    assert len(set(vals)) == 5, f"Expected 5 distinct thresholds, got {res['thresholds']}"
    assert vals[0] > vals[1] > vals[2] > vals[3] > vals[4]


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
    print(f"{len(tests)}/{len(tests)} passed")
