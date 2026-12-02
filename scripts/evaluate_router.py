"""Dev-only evaluation, temperature calibration, threshold generation, and option-order flip test.

Strictly uses dev records only. Never touches test records.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_utils import DEFAULT_QUESTION_CONFIG, build_questions_dict, load_router_question  # noqa: E402

TARGET_SHARES = (0.10, 0.25, 0.50, 0.75, 0.90)
PRIMARY_SHARES = (0.25, 0.50, 0.75)


def probs_to_binary_logits(p_strong: Sequence[float], eps: float = 1e-7) -> np.ndarray:
    """Convert binary probabilities P(strong) into 2-class logits [logit_weak, logit_strong]."""
    p = np.clip(np.asarray(p_strong, dtype=np.float64), eps, 1.0 - eps)
    log_odds = np.log(p / (1.0 - p))
    return np.stack([np.zeros_like(log_odds), log_odds], axis=1)


def apply_temperature_binary(p_strong: Sequence[float], temperature: float, eps: float = 1e-7) -> np.ndarray:
    """Apply scalar temperature T to binary P(strong) via logits / T."""
    logits = probs_to_binary_logits(p_strong, eps=eps) / float(temperature)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    return probs[:, 1]


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert 2-class logits [weak, strong] / temperature to P(strong)."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp_l = np.exp(scaled)
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    return probs[:, 1]


def fit_dev_temperature_from_logits(logits: np.ndarray, y_true: Sequence[int]) -> Dict[str, Any]:
    """Fit scalar temperature on raw dev logits and labels using Laya's fit_temperature_map."""
    import laya

    recs = [
        (0, np.asarray(logits[i], dtype=np.float64), np.array([0.0, 1.0], dtype=np.float64) if int(y_true[i]) == 1 else np.array([1.0, 0.0], dtype=np.float64), 2)
        for i in range(len(y_true))
    ]
    tmap = laya.fit_temperature_map(recs, compute_ece=False)
    applied = float(tmap["temperature"][0])
    clamped_info = tmap.get("temperature_clamped", {}).get("choice")
    return {
        "temperature": applied,
        "clamped": clamped_info is not None,
        "fitted_unclamped": float(clamped_info["fitted"]) if clamped_info else applied,
        "bound": clamped_info["bound"] if clamped_info else None,
    }


def fit_dev_temperature(p_strong: Sequence[float], y_true: Sequence[int]) -> float:
    """Fit scalar temperature on dev predictions and labels using Laya's fit_one_temperature."""
    logits = probs_to_binary_logits(p_strong)
    return fit_dev_temperature_from_logits(logits, y_true)["temperature"]


def compute_ece(p_strong: Sequence[float], y_true: Sequence[int], bins: int = 15) -> float:
    """Compute Expected Calibration Error using Laya's ece_score on predicted class confidence."""
    import laya

    p = np.asarray(p_strong, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    pred = (p >= 0.5).astype(np.int64)
    conf = np.where(pred == 1, p, 1.0 - p)
    correct = (pred == y).astype(np.float64)
    return float(laya.ece_score(conf, correct, bins=bins))


def compute_thresholds(
    p_strong: Sequence[float],
    shares: Sequence[float] = TARGET_SHARES,
) -> Dict[str, float]:
    """Compute thresholds for target strong-model shares on calibrated dev probabilities."""
    p = np.asarray(p_strong, dtype=np.float64)
    out: Dict[str, float] = {}
    for s in shares:
        q = float(np.quantile(p, 1.0 - s))
        out[f"{s:.2f}"] = round(q, 6)
    return out


def compute_routed_accuracy(
    p_strong: Sequence[float],
    weak_correct: Sequence[int],
    strong_correct: Sequence[int],
    threshold: float,
) -> Dict[str, float]:
    """Compute routed-system accuracy and realized strong share at a given threshold."""
    p = np.asarray(p_strong, dtype=np.float64)
    wc = np.asarray(weak_correct, dtype=np.float64)
    sc = np.asarray(strong_correct, dtype=np.float64)
    route_strong = p >= float(threshold)
    correct = np.where(route_strong, sc, wc)
    return {
        "threshold": float(threshold),
        "realized_strong_share": float(route_strong.mean()),
        "routed_accuracy": float(correct.mean()),
    }


def evaluate_logits(
    logits_raw: np.ndarray,
    y_true: Sequence[int],
    weak_correct: Sequence[int],
    strong_correct: Sequence[int],
    logits_flipped_raw: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run full dev evaluation from raw 2-class logits [weak, strong]."""
    y = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits_raw, dtype=np.float64)
    p_raw = logits_to_probs(logits, temperature=1.0)

    cal_info = fit_dev_temperature_from_logits(logits, y)
    temperature = cal_info["temperature"]
    p_cal = logits_to_probs(logits, temperature=temperature)

    pred_cal = (p_cal >= 0.5).astype(np.int64)
    ece_before = compute_ece(p_raw, y)
    ece_after = compute_ece(p_cal, y)

    try:
        auroc = float(roc_auc_score(y, p_cal))
    except ValueError:
        auroc = float("nan")

    cm = confusion_matrix(y, pred_cal, labels=[0, 1]).tolist()
    pos_pred_share = float(pred_cal.mean())
    p_std = float(np.std(p_cal))
    collapsed = bool(pos_pred_share >= 0.98 or pos_pred_share <= 0.02 or p_std < 1e-3)

    thresholds = compute_thresholds(p_cal, TARGET_SHARES)
    routed = {}
    for s in PRIMARY_SHARES:
        key = f"{s:.2f}"
        routed[key] = compute_routed_accuracy(p_cal, weak_correct, strong_correct, thresholds[key])
    mean_routed_acc = float(np.mean([routed[f"{s:.2f}"]["routed_accuracy"] for s in PRIMARY_SHARES]))

    flip_result = None
    if logits_flipped_raw is not None:
        p_flip_cal = logits_to_probs(np.asarray(logits_flipped_raw, dtype=np.float64), temperature=temperature)
        t50 = thresholds["0.50"]
        dec_norm = p_cal >= t50
        dec_flip = p_flip_cal >= t50
        n_flipped = int(np.sum(dec_norm != dec_flip))
        flip_result = {
            "threshold_50": t50,
            "n_total": int(len(y)),
            "n_flipped": n_flipped,
            "flip_rate": float(n_flipped / max(len(y), 1)),
            "flip_rate_pct": round(100.0 * n_flipped / max(len(y), 1), 2),
        }

    return {
        "n_dev": int(len(y)),
        "dev_positive_rate": float(y.mean()),
        "classification": {
            "accuracy": float(accuracy_score(y, pred_cal)),
            "macro_f1": float(f1_score(y, pred_cal, average="macro", zero_division=0)),
            "precision_weak": float(precision_score(y, pred_cal, pos_label=0, zero_division=0)),
            "recall_weak": float(recall_score(y, pred_cal, pos_label=0, zero_division=0)),
            "precision_strong": float(precision_score(y, pred_cal, pos_label=1, zero_division=0)),
            "recall_strong": float(recall_score(y, pred_cal, pos_label=1, zero_division=0)),
            "auroc": auroc,
            "confusion_matrix": cm,
            "pred_distribution": {
                "weak_count": int(np.sum(pred_cal == 0)),
                "strong_count": int(np.sum(pred_cal == 1)),
                "strong_share": pos_pred_share,
            },
        },
        "calibration": {
            **cal_info,
            "ece_before": ece_before,
            "ece_after": ece_after,
        },
        "thresholds": thresholds,
        "routed_system": routed,
        "mean_routed_accuracy_25_50_75": mean_routed_acc,
        "collapsed": collapsed,
        "p_strong_std": p_std,
        "flip_test": flip_result,
    }


def evaluate_predictions(
    p_strong_raw: Sequence[float],
    y_true: Sequence[int],
    weak_correct: Sequence[int],
    strong_correct: Sequence[int],
    p_strong_flipped_raw: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Run full dev evaluation from raw P(strong) probabilities."""
    logits = probs_to_binary_logits(p_strong_raw)
    logits_flip = probs_to_binary_logits(p_strong_flipped_raw) if p_strong_flipped_raw is not None else None
    return evaluate_logits(logits, y_true, weak_correct, strong_correct, logits_flipped_raw=logits_flip)


def score_dev_checkpoint(
    checkpoint_dir: Path,
    dev_jsonl: Path,
    dev_meta_jsonl: Path,
    question_config_path: Path = DEFAULT_QUESTION_CONFIG,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Load a trained Laya checkpoint and run raw-logit dev evaluation + option-order flip test."""
    import contextlib
    import laya.train as lt
    import torch

    cfg_q = load_router_question(question_config_path)
    q_norm = build_questions_dict(cfg_q, reverse_options=False)
    q_flip = build_questions_dict(cfg_q, reverse_options=True)

    dev_rows = [json.loads(l) for l in dev_jsonl.open(encoding="utf-8")]
    meta_rows = [json.loads(l) for l in dev_meta_jsonl.open(encoding="utf-8")]
    y_true = [int(m["strong_needed"]) for m in meta_rows]
    weak_correct = [int(m["weak_correct"]) for m in meta_rows]
    strong_correct = [int(m["strong_correct"]) for m in meta_rows]

    model, tok, cfg = lt.load_checkpoint(str(checkpoint_dir))
    dev = lt.resolve_device("auto")
    model.to(dev)
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))
    parallel = lt.uses_parallel_layout(cfg)

    def _extract_logits(questions_dict: Dict[str, Any], reversed_order: bool) -> np.ndarray:
        replaced = [dict(r, questions=questions_dict) for r in dev_rows]
        items, skipped = lt.items_from_rows(tok, replaced, max_len, head_max_len, label_smoothing=0.0)
        if skipped:
            raise RuntimeError(f"Unexpected skipped dev items during eval: {skipped}")
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
        with ctx:
            recs = lt.calibration_records(
                model, tok, items, dev, max_len, head_max_len, batch_size=batch_size, parallel=parallel
            )
        arr = np.stack([np.asarray(r[1], dtype=np.float64) for r in recs], axis=0)
        if reversed_order:
            arr = arr[:, [1, 0]]
        return arr

    logits_norm = _extract_logits(q_norm, reversed_order=False)
    logits_flip = _extract_logits(q_flip, reversed_order=True)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return evaluate_logits(logits_norm, y_true, weak_correct, strong_correct, logits_flipped_raw=logits_flip)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained Laya checkpoint on dev only.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dev-jsonl", type=Path, default=Path("artifacts/laya_router/prepared/dev.jsonl"))
    ap.add_argument("--dev-meta", type=Path, default=Path("artifacts/laya_router/prepared/dev_meta.jsonl"))
    ap.add_argument("--question-config", type=Path, default=DEFAULT_QUESTION_CONFIG)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report = score_dev_checkpoint(
        args.checkpoint,
        args.dev_jsonl,
        args.dev_meta,
        question_config_path=args.question_config,
        batch_size=args.batch_size,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
