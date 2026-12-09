"""Split the labelled questions into train / dev / test, then write the labels file.

Two jobs, kept separate on purpose:
  1. the SPLIT (which question goes where) is drawn ONCE and saved in data/labels/splits.json.
     After that it never changes, even if grading rules change and some labels flip.
  2. the LABELS FILE (data/labels/labels.jsonl) = graded answers + the saved split.
     Re-run any time after re-grading: questions keep their split, only labels update.

How the split is drawn (seed 0):
  - target 70 / 15 / 15 per group (facts, maths, knowledge, finance)
  - a question only goes to a split listed in its `allowed` (from make_sample.py):
      official test questions -> test only; official train questions -> train/dev;
      our own MMLU-Pro/MMLU/FinKnow questions -> any (prompt-trial items: never test)
  - twin clusters (near-duplicates) move as one unit, so twins never sit in two splits
  - inside each group, each split gets about the same share of strong_needed = 1
    (stratified by label), as far as `allowed` lets it.
    Facts/maths test = the official test questions as they are, so their label mix is whatever it is.

Reads:  data/sample/sample.jsonl, data/labels/graded.jsonl, (data/labels/splits.json if it exists)
Writes: data/labels/splits.json (first run only), data/labels/labels.jsonl

Usage:
    python scripts/make_split.py            # first run: draw + save split; later: reuse it
    python scripts/make_split.py --check    # only print the tables, write nothing
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE = Path("data/sample/sample.jsonl")
GRADED = Path("data/labels/graded.jsonl")
SPLITS = Path("data/labels/splits.json")
OUT = Path("data/labels/labels.jsonl")
SHARE = {"train": 0.70, "dev": 0.15, "test": 0.15}
SEED = 0
GROUPS = ["facts", "maths", "knowledge", "finance"]


def draw_split(sample, label):
    """item_id -> split. `label` = item_id -> strong_needed (0/1)."""
    rng = random.Random(SEED)
    units = defaultdict(list)                          # cluster_id -> item_ids
    for it in sample.values():
        units[it["cluster_id"]].append(it["item_id"])
    split = {}
    for g in GROUPS:
        g_units = [u for u in units.values() if sample[u[0]]["group"] == g]
        n = sum(len(u) for u in g_units)
        # official-test-only questions go to test first; they fill (part of) test's share
        fixed = [u for u in g_units if sample[u[0]]["allowed"] == ["test"]]
        free = [u for u in g_units if sample[u[0]]["allowed"] != ["test"]]
        for u in fixed:
            for i in u:
                split[i] = "test"
        n_fixed = sum(len(u) for u in fixed)
        # how many questions each split still needs in this group
        need = {s: round(SHARE[s] * n) for s in ("dev", "test")}
        need["test"] = max(0, need["test"] - n_fixed)
        need["train"] = n - n_fixed - need["dev"] - need["test"]
        # stratify: each split gets the free questions' label mix
        n_free = n - n_fixed
        pos = sum(label[i] for u in free for i in u) / n_free
        quota = {(s, y): need[s] * (pos if y else 1 - pos) for s in need for y in (0, 1)}
        have = Counter()
        rng.shuffle(free)
        free.sort(key=lambda u: len(sample[u[0]]["allowed"]))   # most restricted first (stable)
        for u in free:
            ys = [label[i] for i in u]
            # pick the allowed split that is furthest below its quota for these labels
            def gap(s):
                return sum((quota[s, y] - have[s, y]) / max(quota[s, y], 1) for y in ys)
            best = max(sample[u[0]]["allowed"], key=lambda s: (gap(s), -["train", "dev", "test"].index(s)))
            for i, y in zip(u, ys):
                split[i] = best
                have[best, y] += 1
    return split


def check(sample, split, label):
    """Stop if any rule is broken. Returns nothing; raises SystemExit with the reason."""
    problems = []
    if set(split) != set(sample):
        problems.append(f"split covers {len(split)} questions, sample has {len(sample)}")
    by_cluster = defaultdict(set)
    for i, s in split.items():
        if s not in sample[i]["allowed"]:
            problems.append(f"{i} in {s}, allowed only {sample[i]['allowed']}")
        by_cluster[sample[i]["cluster_id"]].add(s)
    split_clusters = [c for c, ss in by_cluster.items() if len(ss) > 1]
    if split_clusters:
        problems.append(f"{len(split_clusters)} twin clusters spread over 2+ splits, e.g. {split_clusters[:3]}")
    if problems:
        raise SystemExit("✗ split broken:\n  " + "\n  ".join(problems[:20]))


def print_tables(sample, split, label):
    print(f"{'group':10} {'split':6} {'n':>5} {'share':>6} {'strong_needed':>14}")
    for g in GROUPS + [None]:
        ids = [i for i in split if g is None or sample[i]["group"] == g]
        for s in ("train", "dev", "test"):
            sel = [i for i in ids if split[i] == s]
            if not sel:
                continue
            print(f"{g or 'ALL':10} {s:6} {len(sel):5} {100 * len(sel) / len(ids):5.1f}% "
                  f"{100 * sum(label[i] for i in sel) / len(sel):13.1f}%")
    src = Counter((sample[i]["split_rule"], split[i]) for i in split)
    print("where each kind of question went:", dict(sorted(src.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print tables only, write nothing")
    args = ap.parse_args()

    sample = {it["item_id"]: it for it in map(json.loads, SAMPLE.open())}
    graded = {r["item_id"]: r for r in map(json.loads, GRADED.open())}
    missing = set(sample) - set(graded)
    if missing:
        raise SystemExit(f"✗ {len(missing)} sampled questions are not graded yet "
                         f"(e.g. {sorted(missing)[:3]}) – finish labelling + run grade_answers.py first")
    label = {i: graded[i]["strong_needed"] for i in sample}

    if SPLITS.exists():
        saved = json.loads(SPLITS.read_text())
        split = saved["split"]
        print(f"using the saved split from {SPLITS} (drawn {saved['drawn_with']}) – not redrawing")
    else:
        split = draw_split(sample, label)
        saved = None
        print(f"drew a NEW split (seed {SEED})")
    check(sample, split, label)
    print_tables(sample, split, label)
    if args.check:
        return

    if saved is None:
        SPLITS.write_text(json.dumps({
            "_note": "FROZEN. Which split each question is in. Never redraw after training/evaluation started.",
            "drawn_with": {"seed": SEED, "share": SHARE, "grader_version": graded[next(iter(graded))]["grader_version"]},
            "split": dict(sorted(split.items())),
        }, indent=0) + "\n")
        print(f"-> {SPLITS}")

    with OUT.open("w") as f:
        for i in sorted(sample, key=lambda i: sample[i]["order"]):
            r = graded[i]
            f.write(json.dumps({
                "item_id": i, "group": r["group"], "source": r["source"], "split": split[i],
                "message": r["message"],
                "weak_answer": r["weak_answer"], "strong_answer": r["strong_answer"],
                "weak_correct": r["weak_correct"], "strong_correct": r["strong_correct"],
                "strong_needed": r["strong_needed"],
                "cluster_id": sample[i]["cluster_id"], "grader_version": r["grader_version"],
            }, ensure_ascii=False) + "\n")
    print(f"-> {OUT} ({len(sample)} rows)")


if __name__ == "__main__":
    main()
