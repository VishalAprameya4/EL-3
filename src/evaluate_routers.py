"""Run the preregistered one-time held-out GSM8K routing evaluation."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from router_correctness import TARGET_STRONG_SHARES, fit_and_calibrate, weak_wrong_scores
from evaluation_metrics import score_routes


CSV_FIELDS = (
    "router",
    "target_share",
    "seed",
    "realized_strong_share",
    "accuracy",
    "n_test",
)


def load_test_rows(csv_path):
    """Read held-out queries and labels for the test evaluation step only."""
    queries = []
    weak_correct = []
    strong_correct = []
    with Path(csv_path).open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row.get("split") != "test":
                continue
            query = row.get("query", "").strip()
            weak = row.get("weak_correct", "")
            strong = row.get("strong_correct", "")
            if not query or weak not in {"0", "1"} or strong not in {"0", "1"}:
                raise ValueError("Test rows must have query text and binary correctness labels")
            queries.append(query)
            weak_correct.append(int(weak))
            strong_correct.append(int(strong))
    if not queries:
        raise ValueError("No test rows found in the pilot CSV")
    return (
        queries,
        np.asarray(weak_correct, dtype=np.int64),
        np.asarray(strong_correct, dtype=np.int64),
    )


def load_prediction_records(jsonl_path):
    """Load existing precomputed model answers, keyed by their prompt text."""
    records = {}
    with Path(jsonl_path).open(encoding="utf-8") as jsonl_file:
        for line_number, line in enumerate(jsonl_file, start=1):
            record = json.loads(line)
            if record.get("split") != "test":
                continue
            question = record.get("question", "").strip()
            if not question or question in records:
                raise ValueError(f"Missing or duplicate test question in {jsonl_path}:{line_number}")
            records[question] = record
    return records


def build_demo_predictions(csv_path, thresholds_path, weak_jsonl, strong_jsonl):
    """Materialize fixed per-item decisions and existing answer outputs for replay."""
    model, training_result = fit_and_calibrate(csv_path, seed=0)
    frozen = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    if training_result["thresholds"] != frozen["thresholds"]:
        raise ValueError("Recomputed training-only thresholds differ from the frozen file")

    queries, weak, strong = load_test_rows(csv_path)
    weak_outputs = load_prediction_records(weak_jsonl)
    strong_outputs = load_prediction_records(strong_jsonl)
    if len(weak_outputs) != len(queries) or len(strong_outputs) != len(queries):
        raise ValueError("Precomputed answer files must cover exactly the test rows")
    scores = weak_wrong_scores(model, queries)
    items = []

    for index, (query, weak_label, strong_label) in enumerate(zip(queries, weak, strong)):
        weak_output = weak_outputs.get(query)
        strong_output = strong_outputs.get(query)
        if weak_output is None or strong_output is None:
            raise ValueError(f"Test question {index + 1} is missing a precomputed answer")
        if weak_output.get("gold") != strong_output.get("gold"):
            raise ValueError(f"Weak/strong gold answers disagree for test item {index + 1}")

        decisions = {
            "learned": {},
            "random": {},
            "always weak": False,
            "always strong": True,
        }
        for target_share in TARGET_STRONG_SHARES:
            key = f"{target_share:.2f}"
            tau = frozen["thresholds"][key]["tau"]
            decisions["learned"][key] = bool(scores[index] >= tau)
            decisions["random"][key] = {
                str(seed): bool(np.random.default_rng(seed).random(len(queries))[index] < target_share)
                for seed in (0, 1, 2)
            }

        items.append(
            {
                "item_id": weak_output["item_id"],
                "question": query,
                "gold_answer": weak_output["gold"],
                "weak_answer": weak_output.get("pred"),
                "weak_correct": int(weak_label),
                "strong_answer": strong_output.get("pred"),
                "strong_correct": int(strong_label),
                "decisions": decisions,
            }
        )

    return {
        "notice": "Replay of precomputed outputs. No models run in this app.",
        "n_test": len(items),
        "targets": [float(value) for value in TARGET_STRONG_SHARES],
        "random_seeds": [0, 1, 2],
        "items": items,
    }


def write_demo_predictions(result, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def evaluate(csv_path, thresholds_path):
    """Apply frozen thresholds and preregistered baselines to the test split."""
    model, training_result = fit_and_calibrate(csv_path, seed=0)
    frozen = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    if training_result["thresholds"] != frozen["thresholds"]:
        raise ValueError("Recomputed training-only thresholds differ from the frozen file")

    queries, weak, strong = load_test_rows(csv_path)
    n_test = len(queries)
    scores = weak_wrong_scores(model, queries)
    rows = []

    for target_share in TARGET_STRONG_SHARES:
        key = f"{target_share:.2f}"
        tau = frozen["thresholds"][key]["tau"]
        rows.append(
            score_routes(
                "learned",
                target_share,
                scores >= tau,
                weak,
                strong,
                n_test,
            )
        )

        for seed in (0, 1, 2):
            random_routes = np.random.default_rng(seed).random(n_test) < target_share
            rows.append(
                score_routes(
                    "random",
                    target_share,
                    random_routes,
                    weak,
                    strong,
                    n_test,
                    seed=seed,
                )
            )

        requested_calls = int(round(target_share * n_test))
        rescue_indices = np.flatnonzero((weak == 0) & (strong == 1))
        oracle_routes = np.zeros(n_test, dtype=bool)
        oracle_routes[rescue_indices[:requested_calls]] = True
        rows.append(
            score_routes(
                "oracle upper bound",
                target_share,
                oracle_routes,
                weak,
                strong,
                n_test,
            )
        )

    rows.extend(
        [
            score_routes("always weak", 0.0, np.zeros(n_test), weak, strong, n_test),
            score_routes("always strong", 1.0, np.ones(n_test), weak, strong, n_test),
        ]
    )

    by_target = {}
    comparisons = []
    for target_share in TARGET_STRONG_SHARES:
        learned = next(
            row for row in rows if row["router"] == "learned" and row["target_share"] == target_share
        )
        random_rows = [
            row for row in rows
            if row["router"] == "random" and row["target_share"] == target_share
        ]
        random_accuracy = float(np.mean([row["accuracy"] for row in random_rows]))
        random_share = float(np.mean([row["realized_strong_share"] for row in random_rows]))
        gap = learned["accuracy"] - random_accuracy
        share_difference = learned["realized_strong_share"] - random_share
        comparable = abs(share_difference) <= 0.05
        comparisons.append(
            {
                "target_share": float(target_share),
                "learned_realized_share": learned["realized_strong_share"],
                "random_mean_realized_share": random_share,
                "realized_share_difference": share_difference,
                "realized_shares_within_5_percentage_points": comparable,
                "learned_accuracy": learned["accuracy"],
                "random_mean_accuracy": random_accuracy,
                "accuracy_gap": gap,
                "beats_random_at_similar_realized_share": bool(comparable and gap > 0),
            }
        )
        by_target[str(target_share)] = {
            "random_mean_realized_share": random_share,
            "random_mean_accuracy": random_accuracy,
        }

    return {
        "n_test": n_test,
        "rules": {
            "score": "s = 1 - P(weak_correct=1 | query)",
            "route_strong": "s >= frozen tau",
            "cost_proxy": "one unit per strong call; zero per weak call",
            "random_seeds": [0, 1, 2],
            "random_band": "minimum to maximum accuracy across the three seeds",
            "similar_realized_share": "absolute share difference <= 0.05",
            "oracle": "upper bound; strong only on weak-wrong/strong-right items up to target count",
        },
        "rows": rows,
        "comparisons": comparisons,
    }


def write_outputs(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cost_quality.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(result["rows"])

    (output_dir / "test_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "cost_quality_caption.txt").write_text(
        "Cost proxy = fraction of queries sent to the strong model. Test set n = 200 GSM8K items. Random baseline: mean of 3 seeds, band = min to max.\n",
        encoding="utf-8",
    )

    random_rows = [row for row in result["rows"] if row["router"] == "random"]
    random_means = []
    for share in TARGET_STRONG_SHARES:
        subset = [row for row in random_rows if row["target_share"] == share]
        random_means.append(
            (
                float(np.mean([row["realized_strong_share"] for row in subset])),
                float(np.mean([row["accuracy"] for row in subset])),
                float(min(row["accuracy"] for row in subset)),
                float(max(row["accuracy"] for row in subset)),
            )
        )

    learned = sorted(
        (row for row in result["rows"] if row["router"] == "learned"),
        key=lambda row: row["target_share"],
    )
    if any(c["beats_random_at_similar_realized_share"] for c in result["comparisons"]):
        title = "Learned router beats random at comparable realized shares"
    else:
        title = "Learned router did not beat random at any comparable share"

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    ax.plot(
        [row["realized_strong_share"] for row in learned],
        [row["accuracy"] for row in learned],
        marker="o",
        linewidth=2.4,
        color="#315b8a",
        label="Learned router",
    )
    random_x = [point[0] for point in random_means]
    random_y = [point[1] for point in random_means]
    ax.plot(random_x, random_y, marker="s", linestyle="--", color="#cb6a32", label="Random mean (3 seeds)")
    ax.fill_between(
        random_x,
        [point[2] for point in random_means],
        [point[3] for point in random_means],
        color="#cb6a32",
        alpha=0.18,
        label="Random min–max",
    )
    for router, marker, color, label in (
        ("always weak", "x", "#4a7c59", "Always weak"),
        ("always strong", "D", "#8f4f70", "Always strong"),
        ("oracle upper bound", "*", "#333333", "Oracle upper bound"),
    ):
        subset = sorted(
            (row for row in result["rows"] if row["router"] == router),
            key=lambda row: row["realized_strong_share"],
        )
        if subset:
            ax.plot(
                [row["realized_strong_share"] for row in subset],
                [row["accuracy"] for row in subset],
                marker=marker,
                color=color,
                label=label,
            )
    ax.set_title(title)
    ax.set_xlabel("Realized strong-call share (call-count cost proxy)")
    ax.set_ylabel("Test accuracy")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.savefig(output_dir / "cost_quality.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/routing_pilot.csv")
    parser.add_argument("--thresholds", default="results/phase3_thresholds.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--save-demo-predictions", action="store_true")
    parser.add_argument("--weak-jsonl", default="data/weak_test.jsonl")
    parser.add_argument("--strong-jsonl", default="data/strong_test.jsonl")
    parser.add_argument("--demo-output", default="results/demo_predictions.json")
    args = parser.parse_args()
    if args.save_demo_predictions:
        result = build_demo_predictions(
            args.data, args.thresholds, args.weak_jsonl, args.strong_jsonl
        )
        write_demo_predictions(result, args.demo_output)
        print(f"Saved {result['n_test']} frozen test route records to {args.demo_output}")
        print("No answer models were run; existing weak/strong JSONL outputs were reused.")
        return

    result = evaluate(args.data, args.thresholds)
    write_outputs(result, args.output_dir)
    print(f"Test rows evaluated: {result['n_test']}")
    for row in result["comparisons"]:
        print(
            f"{row['target_share']:.0%}: learned share={row['learned_realized_share']:.3f}, "
            f"random mean share={row['random_mean_realized_share']:.3f}, "
            f"accuracy gap={row['accuracy_gap']:+.4f}, "
            f"comparable={row['realized_shares_within_5_percentage_points']}"
        )
    print(f"Wrote CSV, JSON, plot, and caption under {args.output_dir}")


if __name__ == "__main__":
    main()
