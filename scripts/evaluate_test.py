"""Single held-out test evaluation for Phase 3 Laya router vs baselines.

Follows Notes/03_evaluation.md:
- Baselines: Random, TF-IDF + Logistic Regression (fit on train, thresholded on dev),
  Always Weak, Always Strong, Oracle.
- Pass mark (a): At 25/50/75% strong share, Laya beats Random and TF-IDF with 95% bootstrap CI > 0.
- Pass mark (b): Realized strong share on test within +-5 percentage points of target.
- Pass mark (c): Laya median decision time <= 10% of qwen2.5:1.5b median answer time.

Never prints individual test questions or answers.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_router import (  # noqa: E402
    PRIMARY_SHARES,
    TARGET_SHARES,
    compute_routed_accuracy,
    compute_thresholds,
    logits_to_probs,
)
from router_utils import (  # noqa: E402
    DEFAULT_QUESTION_CONFIG,
    build_questions_dict,
    load_router_question,
    truncate_message,
)


def paired_bootstrap_diff(
    acc_a: Sequence[int] | np.ndarray,
    acc_b: Sequence[int] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute mean difference (A - B) and 95% paired bootstrap CI over items."""
    a = np.asarray(acc_a, dtype=np.float64)
    b = np.asarray(acc_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "beats_zero": bool(lo > 0.0),
    }


def fit_tfidf_baseline(
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Sequence[Dict[str, Any]],
    shares: Sequence[float] = TARGET_SHARES,
) -> Tuple[TfidfVectorizer, LogisticRegression, Dict[str, float], float]:
    """Fit TF-IDF + LogisticRegression on train only and fit thresholds on dev only."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    x_train = vec.fit_transform([r["message"] for r in train_rows])
    y_train = np.array([int(r["strong_needed"]) for r in train_rows], dtype=np.int64)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=0)
    clf.fit(x_train, y_train)

    x_dev = vec.transform([r["message"] for r in dev_rows])
    y_dev = np.array([int(r["strong_needed"]) for r in dev_rows], dtype=np.int64)
    p_dev = clf.predict_proba(x_dev)[:, 1]
    dev_auroc = float(roc_auc_score(y_dev, p_dev))
    thresholds = compute_thresholds(p_dev, shares)
    return vec, clf, thresholds, dev_auroc


def score_laya_test(
    checkpoint_dir: Path,
    test_rows: Sequence[Dict[str, Any]],
    question_config_path: Path,
    temperature: float,
    batch_size: int = 32,
) -> Tuple[np.ndarray, int, Dict[str, float]]:
    """Score test messages with frozen Laya checkpoint (returns P(strong), truncated_count, latency stats)."""
    import laya
    import laya.train as lt
    import torch

    cfg_q = load_router_question(question_config_path)
    q_norm = build_questions_dict(cfg_q, reverse_options=False)

    model, tok, cfg = lt.load_checkpoint(str(checkpoint_dir))
    dev = lt.resolve_device("auto")
    model.to(dev)
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))
    parallel = lt.uses_parallel_layout(cfg)

    from router_utils import compute_state_token_budget

    budget = compute_state_token_budget(tok, cfg_q, max_len=max_len, head_max_len=head_max_len)
    laya_rows = []
    truncated_count = 0
    for r in test_rows:
        tmsg, was_trunc, _, _ = truncate_message(r["message"], tok, budget)
        if was_trunc:
            truncated_count += 1
        laya_rows.append({
            "state": tmsg,
            "questions": q_norm,
            "expected": {cfg_q["question_name"]: "strong" if int(r["strong_needed"]) == 1 else "weak"},
        })

    items, skipped = lt.items_from_rows(tok, laya_rows, max_len, head_max_len, label_smoothing=0.0)
    if skipped:
        raise RuntimeError(f"Unexpected skipped test items: {skipped}")

    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    with ctx:
        recs = lt.calibration_records(
            model, tok, items, dev, max_len, head_max_len, batch_size=batch_size, parallel=parallel
        )
    logits = np.stack([np.asarray(rec[1], dtype=np.float64) for rec in recs], axis=0)
    p_laya = logits_to_probs(logits, temperature=temperature)

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Measure single-query latency via laya.load (matches runtime route() call)
    agent = laya.load(str(checkpoint_dir))
    states = [row["state"] for row in laya_rows]
    for s in states[:10]:
        agent.predict(s, q_norm)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms: List[float] = []
    for s in states[:100]:
        t0 = time.perf_counter()
        agent.predict(s, q_norm)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_stats = {
        "device": dev.type,
        "n_timed": len(latencies_ms),
        "median_ms": round(float(np.median(latencies_ms)), 2),
        "p90_ms": round(float(np.quantile(latencies_ms, 0.90)), 2),
    }
    return p_laya, truncated_count, lat_stats


def weak_model_median_latency_ms(answers_path: Path) -> Dict[str, Any]:
    """Compute qwen2.5:1.5b median answer latency in ms from saved answers.jsonl."""
    secs = []
    for line in answers_path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("model") == "qwen2.5:1.5b" and isinstance(r.get("seconds"), (int, float)):
            secs.append(float(r["seconds"]))
    return {
        "n": len(secs),
        "median_ms": round(median(secs) * 1000.0, 2),
        "p90_ms": round(float(np.quantile(secs, 0.90)) * 1000.0, 2),
    }


def evaluate_test_suite(
    test_rows: Sequence[Dict[str, Any]],
    p_laya: np.ndarray,
    laya_thresholds: Dict[str, float],
    p_tfidf: np.ndarray,
    tfidf_thresholds: Dict[str, float],
    *,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run all test-set comparisons and Pass Mark (a) and (b) checks."""
    wc = np.array([int(r["weak_correct"]) for r in test_rows], dtype=np.int64)
    sc = np.array([int(r["strong_correct"]) for r in test_rows], dtype=np.int64)
    sn = np.array([int(r["strong_needed"]) for r in test_rows], dtype=np.int64)
    groups = np.array([r["group"] for r in test_rows])

    always_weak = float(wc.mean())
    always_strong = float(sc.mean())
    oracle = float(np.maximum(wc, sc).mean())

    laya_auroc = float(roc_auc_score(sn, p_laya))
    tfidf_auroc = float(roc_auc_score(sn, p_tfidf))

    rng = np.random.default_rng(seed)
    by_share: Dict[str, Any] = {}
    pass_a_all = True
    pass_b_all = True

    for s in PRIMARY_SHARES:
        key = f"{s:.2f}"
        t_laya = float(laya_thresholds[key])
        t_tfidf = float(tfidf_thresholds[key])

        laya_route = p_laya >= t_laya
        tfidf_route = p_tfidf >= t_tfidf
        laya_vec = np.where(laya_route, sc, wc)
        tfidf_vec = np.where(tfidf_route, sc, wc)

        laya_res = compute_routed_accuracy(p_laya, wc, sc, t_laya)
        tfidf_res = compute_routed_accuracy(p_tfidf, wc, sc, t_tfidf)

        # Random baseline: analytical expectation + deterministic seeded draw for paired bootstrap
        rand_mask = rng.random(len(test_rows)) < s
        rand_vec = np.where(rand_mask, sc, wc)
        rand_acc_expected = float((1.0 - s) * always_weak + s * always_strong)

        # Also check 200-seed Monte Carlo mean for random
        mc_accs = []
        for _ in range(200):
            m = rng.random(len(test_rows)) < s
            mc_accs.append(float(np.where(m, sc, wc).mean()))

        boot_vs_rand = paired_bootstrap_diff(laya_vec, rand_vec, seed=seed)
        boot_vs_tfidf = paired_bootstrap_diff(laya_vec, tfidf_vec, seed=seed)
        share_err = abs(laya_res["realized_strong_share"] - s)

        pass_a_share = bool(boot_vs_rand["beats_zero"] and boot_vs_tfidf["beats_zero"])
        pass_b_share = bool(share_err <= 0.05)
        pass_a_all = pass_a_all and pass_a_share
        pass_b_all = pass_b_all and pass_b_share

        by_share[key] = {
            "laya": laya_res,
            "tfidf": tfidf_res,
            "random": {
                "expected_accuracy": rand_acc_expected,
                "mc200_mean_accuracy": float(np.mean(mc_accs)),
                "single_draw_share": float(rand_mask.mean()),
                "single_draw_accuracy": float(rand_vec.mean()),
            },
            "gain_vs_random_expected": float(laya_res["routed_accuracy"] - rand_acc_expected),
            "gain_vs_random_bootstrap": boot_vs_rand,
            "gain_vs_tfidf_bootstrap": boot_vs_tfidf,
            "share_error_abs": float(share_err),
            "pass_a_beats_both_ci": pass_a_share,
            "pass_b_within_5pp": pass_b_share,
        }

    by_group: Dict[str, Any] = {}
    for g in ("facts", "maths", "knowledge", "finance"):
        sel = groups == g
        t50 = float(laya_thresholds["0.50"])
        laya_50 = np.where(p_laya[sel] >= t50, sc[sel], wc[sel])
        by_group[g] = {
            "n": int(sel.sum()),
            "strong_needed_rate": float(sn[sel].mean()),
            "always_weak": float(wc[sel].mean()),
            "always_strong": float(sc[sel].mean()),
            "oracle": float(np.maximum(wc[sel], sc[sel]).mean()),
            "laya_at_50_share": float((p_laya[sel] >= t50).mean()),
            "laya_at_50_acc": float(laya_50.mean()),
            "laya_auroc": float(roc_auc_score(sn[sel], p_laya[sel])),
        }

    return {
        "n_test": int(len(test_rows)),
        "test_strong_needed_rate": float(sn.mean()),
        "baselines": {
            "always_weak": always_weak,
            "always_strong": always_strong,
            "oracle": oracle,
        },
        "auroc": {
            "laya": laya_auroc,
            "tfidf": tfidf_auroc,
        },
        "by_target_share": by_share,
        "by_group_at_50": by_group,
        "pass_marks_a_b": {
            "a_decisions_beats_random_and_tfidf_ci": pass_a_all,
            "b_calibration_within_5pp": pass_b_all,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run single held-out test evaluation for Phase 3 Laya router.")
    ap.add_argument("--labels", type=Path, default=Path("data/labels/labels.jsonl"))
    ap.add_argument("--answers", type=Path, default=Path("data/answers/answers.jsonl"))
    ap.add_argument("--checkpoint", type=Path, default=Path("artifacts/laya_router/best"))
    ap.add_argument("--thresholds", type=Path, default=Path("artifacts/laya_router/thresholds.json"))
    ap.add_argument("--calibration", type=Path, default=Path("artifacts/laya_router/calibration.json"))
    ap.add_argument("--question-config", type=Path, default=DEFAULT_QUESTION_CONFIG)
    ap.add_argument("--out", type=Path, default=Path("artifacts/laya_router/test_evaluation.json"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.labels.open(encoding="utf-8")]
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]
    assert len(train_rows) == 4193 and len(dev_rows) == 904 and len(test_rows) == 900

    laya_thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    cal_data = json.loads(args.calibration.read_text(encoding="utf-8"))
    temperature = float(cal_data["temperature"])

    vec, clf, tfidf_thresholds, tfidf_dev_auroc = fit_tfidf_baseline(train_rows, dev_rows)
    p_tfidf_test = clf.predict_proba(vec.transform([r["message"] for r in test_rows]))[:, 1]

    p_laya_test, truncated_test, laya_lat = score_laya_test(
        args.checkpoint, test_rows, args.question_config, temperature, batch_size=args.batch_size
    )
    weak_lat = weak_model_median_latency_ms(args.answers)
    overhead_ratio = laya_lat["median_ms"] / weak_lat["median_ms"]
    pass_c = bool(overhead_ratio <= 0.10)

    suite = evaluate_test_suite(test_rows, p_laya_test, laya_thresholds, p_tfidf_test, tfidf_thresholds)
    result = {
        "checkpoint": str(args.checkpoint),
        "temperature": temperature,
        "laya_thresholds": laya_thresholds,
        "tfidf_dev_auroc": tfidf_dev_auroc,
        "tfidf_thresholds": tfidf_thresholds,
        "test_truncated_messages": truncated_test,
        "latency": {
            "laya": laya_lat,
            "weak_1_5b": weak_lat,
            "overhead_ratio": round(overhead_ratio, 4),
            "pass_c_le_10pct": pass_c,
        },
        **suite,
        "all_pass_marks": {
            "a_decisions": suite["pass_marks_a_b"]["a_decisions_beats_random_and_tfidf_ci"],
            "b_calibration": suite["pass_marks_a_b"]["b_calibration_within_5pp"],
            "c_overhead": pass_c,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
