"""Turn the raw datasets into one question pool: data/pool/pool.jsonl

One line per question, same format for every dataset:
    {"item_id", "group", "source", "origin_split", "split_rule", "message", "gold"}

- message     = what the "user" sends (MCQs include their options, no extra instructions)
- gold        = correct answer: {"type": "text"|"number"|"math"|"choice", ...}
- split_rule  = where the question is allowed to go later:
    "train_side" – from a dataset's train split  -> our train/dev
    "test_side"  – from a dataset's official test/val split -> our test only
    "ours"       – dataset only has a test split -> we split it 70/15/15 ourselves

No sampling here – the pool keeps every usable question. Duplicates are removed by
question text (ignoring MCQ options), keeping one copy: test-side wins, then "ours",
then train-side, so nothing from a test split leaks into training.

Usage:
    python scripts/build_pool.py
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path("data/raw")
OUT_DIR = Path("data/pool")
LETTERS = "ABCDEFGHIJ"
FINANCE_MMLU_PRO = {"business", "economics"}


def read(path):
    return pq.read_table(path).to_pylist()


def mcq_message(question, options):
    lines = [question.strip()] + [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    return "\n".join(lines)


def last_boxed(solution):
    """Contents of the last \\boxed{...} (handles nested braces). None if missing."""
    start = max(solution.rfind("\\boxed{"), solution.rfind("\\fbox{"))
    if start < 0:
        return None
    i = solution.index("{", start) + 1
    depth, j = 1, i
    while j < len(solution) and depth:
        depth += {"{": 1, "}": -1}.get(solution[j], 0)
        j += 1
    return solution[i:j - 1].strip() if depth == 0 else None


# ---------- one reader per dataset: yields (item, skip_reason) ----------

def triviaqa():
    for split, rule in [("validation", "test_side"), ("train", "train_side")]:
        for i, r in enumerate(read(RAW / f"triviaqa/rc.nocontext/{split}/0000.parquet")):
            aliases = sorted(set(r["answer"]["aliases"]) | {r["answer"]["value"]})
            item = dict(item_id=f"triviaqa-{split}-{i:06d}", group="facts", source="triviaqa",
                        origin_split=split, split_rule=rule, message=r["question"].strip(),
                        gold={"type": "text", "aliases": aliases})
            yield item, None if aliases else "no answer"


def nq_open():
    for split, rule in [("validation", "test_side"), ("train", "train_side")]:
        for i, r in enumerate(read(RAW / f"nq_open/nq_open/{split}/0000.parquet")):
            q = r["question"].strip()
            q = q[0].upper() + q[1:] + ("" if q.endswith("?") else "?")   # NQ questions are lowercase, no "?"
            item = dict(item_id=f"nq_open-{split}-{i:06d}", group="facts", source="nq_open",
                        origin_split=split, split_rule=rule, message=q,
                        gold={"type": "text", "aliases": list(r["answer"])})
            yield item, None if r["answer"] else "no answer"


def gsm8k():
    for split, rule in [("test", "test_side"), ("train", "train_side")]:
        for i, r in enumerate(read(RAW / f"gsm8k/main/{split}/0000.parquet")):
            m = re.search(r"####\s*(.+)\s*$", r["answer"])
            ans = m.group(1).replace(",", "").strip() if m else None
            item = dict(item_id=f"gsm8k-{split}-{i:06d}", group="maths", source="gsm8k",
                        origin_split=split, split_rule=rule, message=r["question"].strip(),
                        gold={"type": "number", "answer": ans})
            yield item, None if ans else "no #### answer"


def math():
    for subject_dir in sorted((RAW / "math").iterdir()):
        subject = subject_dir.name
        for split, rule in [("test", "test_side"), ("train", "train_side")]:
            for i, r in enumerate(read(subject_dir / f"{split}/0000.parquet")):
                ans = last_boxed(r["solution"])
                item = dict(item_id=f"math-{subject}-{split}-{i:05d}", group="maths", source="math",
                            origin_split=split, split_rule=rule, message=r["problem"].strip(),
                            gold={"type": "math", "answer": ans, "level": r["level"], "subject": subject})
                yield item, None if ans else "no \\boxed answer"


def mmlu_pro():
    for split in ["validation", "test"]:
        for r in read(RAW / f"mmlu_pro/default/{split}/0000.parquet"):
            finance = r["category"] in FINANCE_MMLU_PRO
            ok = 0 <= r["answer_index"] < len(r["options"]) and LETTERS[r["answer_index"]] == r["answer"]
            item = dict(item_id=f"mmlu_pro-{split}-{r['question_id']:05d}",
                        group="finance" if finance else "knowledge", source="mmlu_pro",
                        origin_split=split, split_rule="ours",
                        message=mcq_message(r["question"], r["options"]),
                        gold={"type": "choice", "answer": r["answer"], "n_options": len(r["options"]),
                              "category": r["category"]})
            yield item, None if ok else "bad answer index"


def finknow():
    rows = [r for r in read(RAW / "bizbench/default/test/0000.parquet") if r["task"] == "FinKnow"]
    for i, r in enumerate(rows):
        opts = r["options"] or []
        idx = int(r["answer"]) if str(r["answer"]).isdigit() else -1
        item = dict(item_id=f"finknow-test-{i:04d}", group="finance", source="finknow",
                    origin_split="test", split_rule="ours",
                    message=mcq_message(r["question"], opts),
                    gold={"type": "choice", "answer": LETTERS[idx] if 0 <= idx < len(opts) else None,
                          "n_options": len(opts)})
        reason = None if (opts and 0 <= idx < len(opts)) else "bad options/answer"
        if r["context"]:
            reason = "needs a document"
        yield item, reason


def mmlu():
    for subject_dir in sorted((RAW / "mmlu").iterdir()):
        subject = subject_dir.name
        for split in ["dev", "validation", "test"]:
            for i, r in enumerate(read(subject_dir / f"{split}/0000.parquet")):
                ok = 0 <= r["answer"] < len(r["choices"])
                item = dict(item_id=f"mmlu-{subject}-{split}-{i:04d}", group="finance", source="mmlu",
                            origin_split=split, split_rule="ours",
                            message=mcq_message(r["question"], r["choices"]),
                            gold={"type": "choice", "answer": LETTERS[r["answer"]] if ok else None,
                                  "n_options": len(r["choices"]), "subject": subject})
                yield item, None if ok else "bad answer index"


READERS = [triviaqa, nq_open, gsm8k, math, mmlu_pro, finknow, mmlu]


def stem(item):
    """Question text only (MCQ options dropped), lowercased, punctuation removed.

    MMLU-Pro reuses MMLU / MATH / TriviaQA questions with different options, so two items
    with the same stem count as the same question.
    """
    text = item["message"]
    if item["gold"]["type"] == "choice":
        text = text.split("\nA. ")[0]
    text = re.sub(r"\s+", " ", text.lower())
    return re.sub(r"[^a-z0-9 ]", "", text).strip()


def main():
    items, skipped = [], Counter()
    for reader in READERS:
        for item, reason in reader():
            if not item["message"]:
                reason = "empty message"
            if reason:
                skipped[(item["source"], reason)] += 1
            else:
                items.append(item)

    # duplicate removal by question stem: keep ONE copy per question.
    # test-side copies win, then "ours", then train-side, so nothing from a test split
    # can show up again in training. Ties: sorted by item_id so the result is repeatable.
    priority = {"test_side": 0, "ours": 1, "train_side": 2}
    items.sort(key=lambda it: (priority[it["split_rule"]], it["item_id"]))
    seen, pool, dupes = {}, [], Counter()
    for it in items:
        key = stem(it)
        if key in seen:
            dupes[(it["source"], "same as " + seen[key])] += 1
            continue
        seen[key] = it["source"]
        pool.append(it)
    pool.sort(key=lambda it: it["item_id"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "pool.jsonl").open("w") as f:
        for it in pool:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    counts = defaultdict(Counter)
    for it in pool:
        counts[(it["group"], it["source"])][it["split_rule"]] += 1
    summary = {
        "total": len(pool),
        "by_group_source": {f"{g}/{s}": dict(c) for (g, s), c in sorted(counts.items())},
        "skipped": {f"{s}: {r}": n for (s, r), n in sorted(skipped.items())},
        "duplicates_removed": {f"{s}: {r}": n for (s, r), n in sorted(dupes.items())},
    }
    (OUT_DIR / "pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{'group':10} {'source':10} {'train_side':>10} {'test_side':>10} {'ours':>7}")
    for (g, s), c in sorted(counts.items()):
        print(f"{g:10} {s:10} {c['train_side']:10} {c['test_side']:10} {c['ours']:7}")
    print(f"\ntotal in pool: {len(pool)}")
    print("skipped:", dict(summary["skipped"]) or "none")
    print("duplicates removed:", dict(summary["duplicates_removed"]) or "none")
    print(f"-> {OUT_DIR / 'pool.jsonl'}")


if __name__ == "__main__":
    main()
