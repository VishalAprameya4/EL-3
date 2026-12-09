"""Step 2 of labelling: mark every saved answer right/wrong and make the label.

    strong_needed = 1  if 1.5B is wrong AND 7B is right,  else 0

Reads:   data/answers/answers.jsonl  (from generate_answers.py)
         data/pool/pool.jsonl        (gold answers)
Writes:  data/labels/graded.jsonl, one line per question answered by BOTH models:
         {item_id, group, source, message, gold,
          weak_answer, strong_answer, weak_extracted, strong_extracted, weak_how, strong_how,
          weak_correct, strong_correct, strong_needed, weak_cut_off, strong_cut_off, grader_version}
         (`split` is added later by the split script)

Rules (agreed, Notes/02_data_and_labels.md):
  where the answer is: last `Final answer:` line -> last \\boxed{} -> last non-empty line
  text   (TriviaQA/NQ): normalised answer contains one of the gold aliases
  number (GSM8K):       strip $ , %  -> compare as numbers
  math   (MATH):        standard MATH equivalence (Hendrycks et al. normalisation)
  choice (MCQ):         exactly ONE option letter ("B and F" = wrong);
                        no letter but text exactly equal to one option = OK

Grading takes seconds, so re-run it whenever the rules change.

Usage:
    python scripts/grade_answers.py
    python scripts/grade_answers.py --answers data/prompt_trials/prompt_trial_v2.jsonl --out /tmp/x.jsonl
    python scripts/grade_answers.py --handcheck 100     # also write a sheet for the hand check
"""

import argparse
import csv
import json
import random
import re
import string
from collections import Counter, defaultdict
from pathlib import Path

from build_pool import LETTERS, last_boxed

GRADER_VERSION = "g2"
ANSWERS = Path("data/answers/answers.jsonl")
POOL = Path("data/pool/pool.jsonl")
SAMPLE = Path("data/sample/sample.jsonl")
OUT = Path("data/labels/graded.jsonl")


# ---------------- 1. find the answer inside the reply ----------------

FINAL_RE = re.compile(r"final answer\s*\**\s*[:：]\s*\**(.*)", re.IGNORECASE)


def extract(reply):
    """-> (answer text, how it was found)."""
    lines = [l.strip() for l in (reply or "").splitlines() if l.strip()]
    for k in range(len(lines) - 1, -1, -1):
        m = FINAL_RE.search(lines[k])
        if m:
            text = m.group(1).strip()
            if not text and k + 1 < len(lines):    # "Final answer:" on its own line
                text = lines[k + 1]
            return text, "final_answer"
    boxed = last_boxed(reply or "")
    if boxed:
        return boxed, "boxed"
    return (lines[-1] if lines else ""), "last_line"


def unwrap(text):
    """Remove markdown / LaTeX wrappers around an answer: **x**, $x$, \\(x\\), \\boxed{x}."""
    t = text.strip()
    if "\\boxed" in t or "\\fbox" in t:
        t = last_boxed(t) or t
    t = t.replace("**", "").replace("`", "")
    t = t.strip().rstrip(".").strip()
    t = re.sub(r"^\\\(|\\\)$|^\\\[|\\\]$", "", t)
    t = t.strip().strip("$").strip()
    return t.rstrip(".").strip()


# ---------------- 2. compare with the gold answer ----------------

# --- text (TriviaQA / NQ): SQuAD-style normalisation ---
def norm_text(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) | {"‘", "’", "“", "”"})
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade_text(answer, gold):
    a = f" {norm_text(answer)} "
    return any(f" {norm_text(al)} " in a for al in gold["aliases"] if norm_text(al))


# --- number (GSM8K) ---
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def to_number(text):
    """Last number in the text, after removing $ , % and thousands separators."""
    t = text.replace("$", "").replace("%", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    nums = NUM_RE.findall(t)
    return float(nums[-1]) if nums else None


def grade_number(answer, gold):
    a, g = to_number(answer), to_number(gold["answer"])
    return a is not None and g is not None and abs(a - g) < 1e-6


# --- math (MATH): normalisation from the MATH paper's is_equiv ---
def _fix_fracs(s):
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub[:1] == "{":
            out += sub
        elif len(sub) < 2:
            return s
        elif sub[1] != "{":
            out += "{" + sub[0] + "}{" + sub[1] + "}" + sub[2:]
        else:
            out += "{" + sub[0] + "}" + sub[1:]
    return out


def _fix_a_slash_b(s):
    parts = s.split("/")
    if len(parts) == 2 and all(re.fullmatch(r"-?\d+", p) for p in parts):
        return "\\frac{" + parts[0] + "}{" + parts[1] + "}"
    return s


def _fix_sqrt(s):
    parts = s.split("\\sqrt")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\sqrt" + (sub if sub[:1] == "{" or not sub else "{" + sub[0] + "}" + sub[1:])
    return out


def norm_math(s):
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    if "\\text{ " in s:                               # units: "10\text{ inches}" -> "10"
        s = s.split("\\text{ ")[0]
    s = re.sub(r"\\(text|textbf|mathrm|mbox)\{([^{}]*)\}", r"\2", s)   # \text{(C)} -> (C)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0].strip()) <= 2:   # "x = 5" -> "5"
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)          # 10,000 -> 10000
    s = re.sub(r"\\frac\{-([^{}]+)\}", r"-\\frac{\1}", s)  # \frac{-33}{2} -> -\frac{33}{2}
    return s.rstrip(".")


def grade_math(answer, gold):
    a, g = norm_math(answer), norm_math(gold["answer"])
    if a == g:
        return True
    try:                                               # "2.50" vs "2.5"
        return abs(float(a) - float(g)) < 1e-6
    except ValueError:
        return False


# --- choice (MCQ) ---
def options_of(message):
    """{"A": "option text", ...} from our "A. text" lines."""
    return {m.group(1): m.group(2).strip()
            for m in re.finditer(r"^([A-J])\. (.*)$", message, re.MULTILINE)}


WORD_AI = re.compile(r"\b[AI](?= (?!is\b|and\b|or\b)[a-z])")


def choice_letter(answer, options):
    """-> (letter or None, reason)."""
    valid = "".join(sorted(options))
    t = re.sub(r"^(the\s+)?(correct\s+)?(answer|option|choice)(\s+is)?\s*[:\-]?\s*", "", answer,
               flags=re.IGNORECASE).strip()
    # "B and F", "B, C", "A/B"  -> more than one option = wrong
    if re.match(rf"^\(?[{valid}]\)?\s*(,|and|or|&|/)\s*\(?[{valid}]\)?(?![A-Za-z])", t):
        return None, "several letters"
    # "A"/"I" used as an English word ("I think ...", "A firm ...") is not an option letter
    t_letters = WORD_AI.sub(" ", t)
    m = re.match(rf"^\(?([{valid}])\)?(?=$|[\s.):,])", t_letters)
    if m:
        return m.group(1), "letter"
    # letter somewhere inside, e.g. "The answer is (B)."
    found = {x for x in re.findall(rf"(?<![A-Za-z0-9])\(?([{valid}])\)?(?![A-Za-z0-9])", t_letters)}
    if len(found) == 1:
        return found.pop(), "letter"
    if len(found) > 1:
        return None, "several letters"
    # no letter: exact option text?
    same = [k for k, v in options.items() if norm_text(v) == norm_text(t)]
    if len(same) == 1:
        return same[0], "option text"
    return None, "no letter"


def grade_choice(answer, gold, message):
    letter, _ = choice_letter(answer, options_of(message))
    return letter is not None and letter == gold["answer"]


# ---------------- 3. put it together ----------------

def grade(reply, item):
    """-> (correct 0/1, extracted answer, how found)."""
    raw, how = extract(reply)
    answer = unwrap(raw)
    gold = item["gold"]
    if not answer:
        return 0, answer, how
    if gold["type"] == "text":
        ok = grade_text(answer, gold)
    elif gold["type"] == "number":
        ok = grade_number(answer, gold)
    elif gold["type"] == "math":
        ok = grade_math(answer, gold)
    elif gold["type"] == "choice":
        ok = grade_choice(answer, gold, item["message"])
    else:
        raise ValueError(gold["type"])
    return int(ok), answer, how


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, default=ANSWERS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--handcheck", type=int, default=0,
                    help="also write N random TRAIN-SIDE questions to a CSV for the hand check")
    args = ap.parse_args()

    weak, strong = "qwen2.5:1.5b", "qwen2.5:7b"
    replies = defaultdict(dict)                          # item_id -> model -> row
    for line in args.answers.open():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        replies[r["item_id"]][r["model"]] = r
    pool = {}
    source_items = POOL if POOL.exists() else SAMPLE
    for line in source_items.open():
        it = json.loads(line)
        if it["item_id"] in replies:
            pool[it["item_id"]] = it

    rows, how_counts = [], Counter()
    for item_id, by_model in sorted(replies.items()):
        if weak not in by_model or strong not in by_model:
            continue                                     # wait until both models answered
        item = pool[item_id]
        row = {k: item[k] for k in ("item_id", "group", "source", "split_rule", "message", "gold")}
        for tag, m in (("weak", weak), ("strong", strong)):
            r = by_model[m]
            ok, ans, how = grade(r["reply"], item)
            row.update({f"{tag}_answer": r["reply"], f"{tag}_extracted": ans, f"{tag}_how": how,
                        f"{tag}_correct": ok, f"{tag}_cut_off": r.get("done_reason") == "length"})
            how_counts[(tag, how)] += 1
        row["strong_needed"] = int(row["weak_correct"] == 0 and row["strong_correct"] == 1)
        row["grader_version"] = GRADER_VERSION
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"{'group':10} {'n':>5} {'1.5B right':>11} {'7B right':>9} {'strong_needed':>14}")
    for g in ["facts", "maths", "knowledge", "finance", None]:
        sel = [r for r in rows if g is None or r["group"] == g]
        if not sel:
            continue
        n = len(sel)
        pct = lambda key: f"{100 * sum(r[key] for r in sel) / n:.0f}%"
        print(f"{g or 'ALL':10} {n:5} {pct('weak_correct'):>11} {pct('strong_correct'):>9} "
              f"{pct('strong_needed'):>14}")
    print("answer found by:", {f"{t}/{h}": n for (t, h), n in sorted(how_counts.items())})
    print(f"-> {args.out}")

    if args.handcheck:
        pick = [r for r in rows if r["split_rule"] == "train_side"]   # never look at possible test items
        random.Random(0).shuffle(pick)
        path = args.out.with_name("handcheck.csv")
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "model", "question", "gold", "reply", "extracted",
                        "grader_says", "human_says (1/0)", "note"])
            for r in pick[:args.handcheck]:
                gold = r["gold"].get("answer") or " | ".join(r["gold"].get("aliases", [])[:5])
                for tag, m in (("weak", weak), ("strong", strong)):
                    w.writerow([r["item_id"], m, r["message"], gold, r[f"{tag}_answer"],
                                r[f"{tag}_extracted"], r[f"{tag}_correct"], "", ""])
        print(f"hand-check sheet ({min(len(pick), args.handcheck)} questions x 2 models) -> {path}")


if __name__ == "__main__":
    main()
