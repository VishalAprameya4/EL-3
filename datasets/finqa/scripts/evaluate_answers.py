"""
Phase 3 — Answer Checker & Routing Label Generator
Compares raw model responses to gold answers and produces
the routing label CSV used to train Laya and the baseline.

Usage (run AFTER both weak and strong inference are done):
    python datasets/finqa/scripts/evaluate_answers.py \
        --weak_raw   datasets/finqa/results/train_weak_raw.jsonl \
        --strong_raw datasets/finqa/results/train_strong_raw.jsonl \
        --out_dir    datasets/finqa/results \
        --split      train

Output: datasets/finqa/results/routing_labels.csv
Columns: id, query, gold_answer, weak_correct, strong_correct, split
"""

import argparse
import json
import os
import re
import csv

TOLERANCE = 0.02   # 2% relative tolerance for numeric match


def extract_number(text: str):
    """
    Extract the first number from model response text.
    Returns float or None.
    """
    text = str(text).strip().lower()
    # Remove common units/formatting
    text = re.sub(r"[,$%]", "", text)
    text = re.sub(r"\s*(million|billion|thousand|mn|bn|k)\b", "", text)
    # Find first float/int in the text
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match:
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


def is_correct(gold: str, response: str) -> int:
    """
    Returns 1 if the response is numerically close to gold, else 0.
    Uses relative tolerance of TOLERANCE (2%).
    """
    gold_num = extract_number(gold)
    resp_num = extract_number(response)

    if gold_num is None or resp_num is None:
        return 0

    # Exact match
    if gold_num == resp_num:
        return 1

    # Relative tolerance (avoid div-by-zero)
    if abs(gold_num) > 1e-9:
        rel_err = abs(gold_num - resp_num) / abs(gold_num)
        return 1 if rel_err <= TOLERANCE else 0

    # Both near-zero
    return 1 if abs(gold_num - resp_num) < 1e-6 else 0


def load_jsonl(path: str) -> dict:
    """Load a JSONL file and return a dict keyed by id."""
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            records[row["id"]] = row
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weak_raw",   required=True)
    parser.add_argument("--strong_raw", required=True)
    parser.add_argument("--out_dir",    default="datasets/finqa/results")
    parser.add_argument("--split",      default="train",
                        choices=["train", "dev", "test"])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    weak   = load_jsonl(args.weak_raw)
    strong = load_jsonl(args.strong_raw)

    # Only keep IDs present in both
    common_ids = sorted(set(weak.keys()) & set(strong.keys()))
    print(f"Common IDs: {len(common_ids)} "
          f"(weak={len(weak)}, strong={len(strong)})")

    rows = []
    for qid in common_ids:
        w = weak[qid]
        s = strong[qid]
        gold = w["gold_answer"]

        wc = is_correct(gold, w["raw_response"])
        sc = is_correct(gold, s["raw_response"])

        rows.append({
            "id":             qid,
            "query":          w["question"],
            "gold_answer":    gold,
            "weak_response":  w["raw_response"][:200],
            "strong_response":s["raw_response"][:200],
            "weak_correct":   wc,
            "strong_correct": sc,
            "split":          args.split,
        })

    out_path = os.path.join(args.out_dir, f"{args.split}_routing_labels.csv")
    fieldnames = ["id", "query", "gold_answer",
                  "weak_response", "strong_response",
                  "weak_correct", "strong_correct", "split"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Print summary stats
    total      = len(rows)
    weak_acc   = sum(r["weak_correct"]   for r in rows) / total
    strong_acc = sum(r["strong_correct"] for r in rows) / total
    both_right = sum(r["weak_correct"] == 1 and r["strong_correct"] == 1 for r in rows)
    only_strong= sum(r["weak_correct"] == 0 and r["strong_correct"] == 1 for r in rows)
    both_wrong = sum(r["weak_correct"] == 0 and r["strong_correct"] == 0 for r in rows)

    print(f"\n{'='*50}")
    print(f"Split:          {args.split}")
    print(f"Total items:    {total}")
    print(f"Weak accuracy:  {weak_acc:.4f}  ({sum(r['weak_correct'] for r in rows)}/{total})")
    print(f"Strong accuracy:{strong_acc:.4f}  ({sum(r['strong_correct'] for r in rows)}/{total})")
    print(f"Both correct:   {both_right}  (routing gain = 0 for these)")
    print(f"Only strong OK: {only_strong}  (routing matters most here)")
    print(f"Both wrong:     {both_wrong}  (neither model can help)")
    print(f"\nRouting label CSV: {out_path}")


if __name__ == "__main__":
    main()
