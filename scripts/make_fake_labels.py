"""FAKE labels file so Laya training code can be built before real labels exist.

Same columns as the real labels file (Notes/interfaces.md), but weak_correct /
strong_correct are random coin flips and the split is random. Every row has "fake": true.
NEVER use this for anything you report.

Reads:  data/sample/sample.jsonl
Writes: data/labels/fake_labels.jsonl

Usage:
    python scripts/make_fake_labels.py            # 800 rows
    python scripts/make_fake_labels.py --n 2000
"""

import argparse
import json
import random
from pathlib import Path

SAMPLE = Path("data/sample/sample.jsonl")
OUT = Path("data/labels/fake_labels.jsonl")
# rough guesses of how often each model is right, only to get a realistic label mix
P_RIGHT = {"facts": (0.35, 0.55), "maths": (0.55, 0.75), "knowledge": (0.30, 0.50), "finance": (0.45, 0.65)}
SPLIT_W = {"train": 0.70, "dev": 0.15, "test": 0.15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    sample = sorted((json.loads(l) for l in SAMPLE.open()), key=lambda it: it["order"])[:args.n]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for it in sample:
            pw, ps = P_RIGHT[it["group"]]
            weak = int(rng.random() < pw)
            strong = int(weak or rng.random() < (ps - pw) / (1 - pw))
            splits = it["allowed"]
            split = rng.choices(splits, weights=[SPLIT_W[s] for s in splits])[0]
            f.write(json.dumps({
                "item_id": it["item_id"], "group": it["group"], "source": it["source"],
                "split": split, "message": it["message"],
                "weak_answer": "(fake)", "strong_answer": "(fake)",
                "weak_correct": weak, "strong_correct": strong,
                "strong_needed": int(weak == 0 and strong == 1),
                "cluster_id": it["cluster_id"], "fake": True,
            }, ensure_ascii=False) + "\n")
    print(f"wrote {len(sample)} FAKE rows -> {OUT}")


if __name__ == "__main__":
    main()
