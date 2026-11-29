"""Step 1 of labelling: ask BOTH models every sampled question and save their raw answers.

Grading (right/wrong) is a separate step, so we can fix grading rules later without
re-running the models.

Reads:   config/generation.json   (frozen prompt + settings – the same file the app uses)
         data/sample/sample.jsonl (questions, in labelling order)
Writes:  data/answers/answers.jsonl, one line per (question, model):
         {item_id, group, model, model_digest, prompt_version, reply, done_reason,
          out_tokens, prompt_tokens, seconds, load_seconds, when}

Safe to stop any time (Ctrl+C). Run it again and it continues where it left off:
answers already in the file are skipped.

Works in small chunks: 1.5B answers a chunk, then 7B answers the same chunk, so both
models always have the same questions done.

Usage:
    python scripts/generate_answers.py --limit 200      # first 200 questions (in order)
    python scripts/generate_answers.py --limit 200 --dry-run
    python scripts/generate_answers.py                  # everything (days on our laptop!)
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from check_gpu_fit import EXPECTED_DIGESTS

CONFIG = Path("config/generation.json")
SAMPLE = Path("data/sample/sample.jsonl")
OUT = Path("data/answers/answers.jsonl")
OLLAMA = "http://localhost:11434"


def done_keys():
    """(item_id, model) pairs already answered."""
    if not OUT.exists():
        return set()
    keys = set()
    for line in OUT.open():
        try:
            r = json.loads(line)
            keys.add((r["item_id"], r["model"]))
        except json.JSONDecodeError:
            pass                                  # half-written last line after a crash
    return keys


def installed_digests():
    return {m["name"]: m["digest"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=10).json()["models"]}


def ask(model, message, cfg):
    t = time.time()
    r = requests.post(f"{OLLAMA}/api/chat", timeout=1800, json={
        "model": model,
        "messages": [{"role": "system", "content": cfg["system_prompt"]},
                     {"role": "user", "content": message}],
        "options": cfg["ollama_options"],
        "stream": False,
        "keep_alive": "30m",
    })
    r.raise_for_status()
    r = r.json()
    return {
        "reply": r["message"]["content"],
        "done_reason": r.get("done_reason"),          # "length" = cut off at num_predict
        "out_tokens": r.get("eval_count"),
        "prompt_tokens": r.get("prompt_eval_count"),
        "seconds": round(time.time() - t, 2),
        "load_seconds": round(r.get("load_duration", 0) / 1e9, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N questions of the labelling order")
    ap.add_argument("--chunk", type=int, default=20, help="questions per model before switching")
    ap.add_argument("--dry-run", action="store_true", help="show what would run, call nothing")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text())
    models = [cfg["models"]["weak"], cfg["models"]["strong"]]
    sample = sorted((json.loads(l) for l in SAMPLE.open()), key=lambda it: it["order"])
    if args.limit:
        sample = sample[:args.limit]

    done = done_keys()
    todo = [it for it in sample if any((it["item_id"], m) not in done for m in models)]
    print(f"prompt {cfg['prompt_version']} | {len(sample)} questions selected, "
          f"{len(sample) - len(todo)} already done, {len(todo)} to do")
    if args.dry_run:
        for it in todo[:5]:
            print(f"  #{it['order']:<5} {it['group']:9} {it['item_id']}: {it['message'][:70]!r}")
        print("  ..." if len(todo) > 5 else "")
        return

    # refuse to label with a different model build than the one recorded in Notes/run_log.md
    have = installed_digests()
    for m in models:
        if have.get(m) != EXPECTED_DIGESTS[m]:
            sys.exit(f"✗ {m}: installed build {str(have.get(m))[:12]} is not the recorded one "
                     f"{EXPECTED_DIGESTS[m][:12]} – stop and tell the team.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    start, n_calls = time.time(), 0
    with OUT.open("a") as f:
        for c in range(0, len(todo), args.chunk):
            chunk = todo[c:c + args.chunk]
            for m in models:
                for it in chunk:
                    if (it["item_id"], m) in done:
                        continue
                    res = ask(m, it["message"], cfg)
                    row = {"item_id": it["item_id"], "group": it["group"], "model": m,
                           "model_digest": EXPECTED_DIGESTS[m], "prompt_version": cfg["prompt_version"],
                           **res, "when": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    n_calls += 1
                    cut = " CUT OFF" if res["done_reason"] == "length" else ""
                    print(f"  #{it['order']:<5} {m:13} {it['group']:9} {res['out_tokens']:>5} tok "
                          f"{res['seconds']:>7.1f} s{cut}", flush=True)
            done_q = min(c + args.chunk, len(todo))
            mins = (time.time() - start) / 60
            print(f"-- {done_q}/{len(todo)} questions, {mins:.1f} min so far "
                  f"(~{mins / done_q * (len(todo) - done_q):.0f} min left)", flush=True)
    print(f"done: {n_calls} answers added -> {OUT}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped – run again to continue where it left off")
