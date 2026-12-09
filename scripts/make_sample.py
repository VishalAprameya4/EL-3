"""Pick the questions we will label: data/sample/sample.jsonl

We can't label all 211k pool questions, so we draw a sample per group, check it for
near-duplicates, and put it in a labelling order.

What it does:
  1. per group, draw up to --per-group questions (sources share it equally).
     Datasets with a real train/test split: 15% from their test side, 85% from train side,
     so our test split ends up ~15% of every group.
  2. near-duplicates: questions whose wording is >= --sim similar (TF-IDF on character
     5-grams, MCQ options and LaTeX commands ignored) are joined into one "twin cluster".
     A cluster always goes into ONE split later. If a cluster mixes an official-test question
     with non-test ones, the non-test ones are dropped (test questions can't move).
  3. every question gets `allowed` = the splits it may go to:
        test_side  -> ["test"]
        train_side -> ["train", "dev"]
        ours       -> ["train", "dev", "test"]   (minus "test" for the prompt-trial items)
     and a cluster's `allowed` is what all its members allow.
  4. `order` = labelling order. Groups take turns (facts, maths, knowledge, finance, ...),
     random inside a group, so if labelling stops early the labelled part is still balanced.

The actual train/dev/test assignment happens AFTER labelling (scripts/split_sample.py, later),
because we stratify by label and we don't know labels yet.

Usage:
    python scripts/make_sample.py                  # defaults below
    python scripts/make_sample.py --per-group 1500 --sim 0.85 --seed 0
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from build_pool import stem   # same "question text without options" as the exact dedupe

POOL = Path("data/pool/pool.jsonl")
OUT_DIR = Path("data/sample")
GROUPS = ["facts", "maths", "knowledge", "finance"]
TEST_SHARE = 0.15
# used while choosing the prompt (Notes/02_data_and_labels.md) -> never in test
NEVER_TEST = {"mmlu_pro-test-09820", "mmlu_pro-test-04443", "finknow-test-0189", "mmlu_pro-test-07535"}
ALLOWED = {"test_side": {"test"}, "train_side": {"train", "dev"}, "ours": {"train", "dev", "test"}}


def draw(pool, per_group, rng):
    """Random draw per group -> list of items. Each source gets an equal share of its group."""
    by = defaultdict(list)                       # (group, source, split_rule) -> items
    for it in pool:
        by[(it["group"], it["source"], it["split_rule"])].append(it)
    for items in by.values():
        items.sort(key=lambda it: it["item_id"])
        rng.shuffle(items)

    chosen = []
    for g in GROUPS:
        sources = sorted({s for (gg, s, _) in by if gg == g})
        share = per_group // len(sources)
        for s in sources:
            test, train = by[(g, s, "test_side")], by[(g, s, "train_side")]
            if test or train:                    # dataset with its own train/test split
                n_test = round(share * TEST_SHARE)
                chosen += test[:n_test] + train[:share - n_test]
            else:
                chosen += by[(g, s, "ours")][:share]
    return chosen


LATEX_CMD = re.compile(r"\\(begin|end)\{[a-z*]+\}|\\[a-zA-Z]+")


def compare_text(item):
    """Text used for the near-duplicate check: LaTeX command names removed (otherwise every
    \\begin{pmatrix} question looks alike), then the same stem as the exact dedupe."""
    return stem({**item, "message": LATEX_CMD.sub(" ", item["message"])})


def twin_clusters(items, threshold, chunk=1000):
    """Union-find over pairs with cosine similarity >= threshold. Returns (cluster ids, pairs)."""
    texts = [compare_text(it) for it in items]
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(5, 5), sublinear_tf=True).fit_transform(texts)
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for start in range(0, len(items), chunk):
        sims = (X[start:start + chunk] @ X.T).toarray()
        for r, c in zip(*np.nonzero(sims >= threshold)):
            i = start + r
            if i < c:
                pairs.append((i, int(c), float(sims[r, c])))
                parent[find(i)] = find(int(c))
    return [find(i) for i in range(len(items))], pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=1500,
                    help="more than we expect to label; labelling stops when time runs out")
    ap.add_argument("--sim", type=float, default=0.85, help="near-duplicate cut-off")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pool = [json.loads(line) for line in POOL.open()]
    items = draw(pool, args.per_group, rng)

    # ---- near-duplicates ----
    roots, pairs = twin_clusters(items, args.sim)
    members = defaultdict(list)
    for i, r in enumerate(roots):
        members[r].append(i)

    for it in items:
        it["allowed"] = set(ALLOWED[it["split_rule"]])
        if it["item_id"] in NEVER_TEST:
            it["allowed"].discard("test")

    dropped = []
    for r, idx in members.items():
        if len(idx) > 1 and any(items[i]["split_rule"] == "test_side" for i in idx):
            for i in idx:                            # official-test twin wins
                if items[i]["split_rule"] != "test_side":
                    dropped.append(i)
    drop = set(dropped)

    sample = []
    for r, idx in members.items():
        keep = [i for i in idx if i not in drop]
        allowed = set.intersection(*(items[i]["allowed"] for i in keep)) if keep else set()
        cid = min(items[i]["item_id"] for i in idx)  # stable, readable cluster name
        for i in keep:
            it = items[i]
            it["cluster_id"] = cid
            it["cluster_size"] = len(keep)
            it["allowed"] = sorted(allowed)
            sample.append(it)
    if any(not it["allowed"] for it in sample):
        raise SystemExit("a twin cluster has no split it can go to – check the rules")

    # ---- labelling order: groups take turns, random inside a group ----
    queues = {g: [it for it in sample if it["group"] == g] for g in GROUPS}
    for g in GROUPS:
        queues[g].sort(key=lambda it: it["item_id"])
        rng.shuffle(queues[g])
    ordered = []
    while any(queues.values()):
        for g in GROUPS:
            if queues[g]:
                ordered.append(queues[g].pop())
    for n, it in enumerate(ordered):
        it["order"] = n

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "sample.jsonl").open("w") as f:
        for it in ordered:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # ---- summary ----
    counts = defaultdict(Counter)
    for it in ordered:
        counts[(it["group"], it["source"])][it["split_rule"]] += 1
    multi = Counter(it["cluster_size"] for it in ordered if it["cluster_size"] > 1)
    pair_examples = sorted(pairs, key=lambda p: p[2])
    summary = {
        "args": vars(args),
        "drawn": len(items), "dropped_test_twins": len(drop), "in_sample": len(ordered),
        "by_group_source": {f"{g}/{s}": dict(c) for (g, s), c in sorted(counts.items())},
        "twin_pairs": len(pairs),
        "questions_in_twin_clusters": sum(multi.values()),
        "dropped": [items[i]["item_id"] for i in sorted(drop)],
        "pair_examples": [{"sim": round(s, 3), "a": items[i]["message"][:200], "b": items[j]["message"][:200],
                           "a_id": items[i]["item_id"], "b_id": items[j]["item_id"]}
                          for i, j, s in pair_examples],
    }
    (OUT_DIR / "sample_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(f"{'group':10} {'source':10} {'train_side':>10} {'test_side':>10} {'ours':>7}")
    for (g, s), c in sorted(counts.items()):
        print(f"{g:10} {s:10} {c['train_side']:10} {c['test_side']:10} {c['ours']:7}")
    print(f"\ndrawn {len(items)}, dropped {len(drop)} (twin of an official-test question), "
          f"kept {len(ordered)}")
    print(f"twin pairs >= {args.sim}: {len(pairs)}  |  questions in twin clusters: {sum(multi.values())}")
    print(f"-> {OUT_DIR / 'sample.jsonl'}  (+ sample_summary.json with every twin pair)")


if __name__ == "__main__":
    main()
