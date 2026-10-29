"""Train a correctness router and calibrate validation-only call thresholds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


TARGET_STRONG_SHARES = (0.25, 0.50, 0.75)
DEFAULT_SEED = 0


def load_training_rows(csv_path):
    """Read query and weak_correct from train rows; skip other splits."""
    queries = []
    labels = []
    split_tags = []
    with Path(csv_path).open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            split = row.get("split")
            if split != "train":
                continue
            query = row.get("query", "").strip()
            label = row.get("weak_correct", "")
            if not query:
                raise ValueError("Training rows must have a non-empty query")
            if label not in {"0", "1"}:
                raise ValueError(f"Training weak_correct must be 0 or 1, got {label!r}")
            queries.append(query)
            labels.append(int(label))
            split_tags.append(split)

    if not queries:
        raise ValueError("No training rows found in the input CSV")
    if len(set(labels)) != 2:
        raise ValueError("Training rows must contain both weak_correct classes")
    return queries, np.asarray(labels, dtype=np.int64), split_tags


def build_router(seed=DEFAULT_SEED):
    """Build the TF-IDF plus logistic-regression correctness classifier."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=seed),
            ),
        ]
    )


def weak_wrong_scores(model, queries):
    """Return s = 1 - P(weak_correct=1 | query); larger scores route strong."""
    probabilities = model.predict_proba(queries)
    weak_correct_class_index = list(model.classes_).index(1)
    p_weak = probabilities[:, weak_correct_class_index]
    return 1.0 - p_weak


def fit_and_calibrate(csv_path, seed=DEFAULT_SEED):
    """Fit on 90% of training rows and calibrate only on the other 10%."""
    queries, labels, split_tags = load_training_rows(csv_path)
    (
        fit_queries,
        validation_queries,
        fit_labels,
        validation_labels,
        fit_split_tags,
        validation_split_tags,
    ) = train_test_split(
        queries,
        labels,
        split_tags,
        test_size=0.10,
        random_state=seed,
        stratify=labels,
    )

    model = build_router(seed)
    model.fit(fit_queries, fit_labels)
    validation_scores = weak_wrong_scores(model, validation_queries)

    rows_passed_to_fit_or_calibration = fit_split_tags + validation_split_tags
    test_rows_used = sum(split == "test" for split in rows_passed_to_fit_or_calibration)

    thresholds = {}
    for target_share in TARGET_STRONG_SHARES:
        tau = float(np.quantile(validation_scores, 1.0 - target_share))
        strong_calls = int(np.count_nonzero(validation_scores >= tau))
        thresholds[f"{target_share:.2f}"] = {
            "target_strong_share": target_share,
            "tau": tau,
            "validation_strong_calls": strong_calls,
            "validation_size": len(validation_scores),
            "validation_strong_share": strong_calls / len(validation_scores),
        }

    result = {
        "model": {
            "type": "LogisticRegression",
            "features": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_iter": 1000,
            "random_state": seed,
        },
        "input": "query text only",
        "target": "weak_correct",
        "score": "s = 1 - P(weak_correct=1 | query); higher scores route to strong",
        "routing_rule": "route to strong if s >= tau",
        "threshold_method": "numpy.quantile(validation_scores, 1 - target_share), method=linear",
        "seed": seed,
        "sizes": {
            "training_rows": len(queries),
            "fit_rows": len(fit_queries),
            "validation_rows": len(validation_queries),
            "fit_fraction": 0.90,
            "validation_fraction": 0.10,
            "fit_class_counts": {
                "weak_correct_0": int(np.count_nonzero(fit_labels == 0)),
                "weak_correct_1": int(np.count_nonzero(fit_labels == 1)),
            },
            "validation_class_counts": {
                "weak_correct_0": int(np.count_nonzero(validation_labels == 0)),
                "weak_correct_1": int(np.count_nonzero(validation_labels == 1)),
            },
        },
        "thresholds": thresholds,
        "test_rows_used": test_rows_used,
    }
    return model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/routing_pilot.csv")
    parser.add_argument("--output", default="results/phase3_thresholds.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    _, result = fit_and_calibrate(args.data, seed=args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Training rows: {result['sizes']['training_rows']}")
    print(
        f"Fit rows: {result['sizes']['fit_rows']}; "
        f"validation rows: {result['sizes']['validation_rows']}"
    )
    for share, values in result["thresholds"].items():
        print(
            f"Target strong share {float(share):.0%}: tau={values['tau']:.8f}, "
            f"validation calls={values['validation_strong_calls']}/"
            f"{values['validation_size']} ({values['validation_strong_share']:.3f})"
        )
    print(f"Wrote validation-only thresholds to {output_path}")
    print("Test rows used: 0")


if __name__ == "__main__":
    main()
