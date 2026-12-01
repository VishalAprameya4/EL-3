"""Prepare Laya-formatted train/dev JSONL files from labels.jsonl.

Strictly excludes `split == "test"` records. Never inspects or materializes test data.

Usage:
    python scripts/prepare_laya_data.py
    python scripts/prepare_laya_data.py --input data/labels/fake_labels.jsonl --out-dir artifacts/laya_router/prepared_fake
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router_utils import (  # noqa: E402
    DEFAULT_QUESTION_CONFIG,
    build_questions_dict,
    compute_state_token_budget,
    load_router_question,
    resolve_pinned_model_dir,
    truncate_message,
)

DEFAULT_INPUT = Path("data/labels/labels.jsonl")
DEFAULT_OUT_DIR = Path("artifacts/laya_router/prepared")


def prepare_splits(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = DEFAULT_OUT_DIR,
    question_config_path: Path = DEFAULT_QUESTION_CONFIG,
    model_dir: str | None = None,
) -> dict:
    from transformers import AutoTokenizer

    cfg = load_router_question(question_config_path)
    questions = build_questions_dict(cfg, reverse_options=False)
    qname = cfg["question_name"]

    resolved = model_dir or resolve_pinned_model_dir()
    tok = AutoTokenizer.from_pretrained(str(Path(resolved) / "tokenizer"))
    rl_cfg = json.loads((Path(resolved) / "rl_agent_config.json").read_text(encoding="utf-8"))
    max_len = int(rl_cfg.get("max_len", 512))
    head_max_len = int(rl_cfg.get("head_max_len", 192))
    state_budget = compute_state_token_budget(tok, cfg, max_len=max_len, head_max_len=head_max_len)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.jsonl"
    dev_out = out_dir / "dev.jsonl"
    dev_meta_out = out_dir / "dev_meta.jsonl"

    stats = {
        "input": str(input_path),
        "question_config_version": cfg["version"],
        "max_len": max_len,
        "head_max_len": head_max_len,
        "state_token_budget": state_budget,
        "train": {"count": 0, "strong_needed_1": 0, "truncated": 0},
        "dev": {"count": 0, "strong_needed_1": 0, "truncated": 0},
        "test_skipped": 0,
    }

    with (
        input_path.open(encoding="utf-8") as fin,
        train_out.open("w", encoding="utf-8") as ftrain,
        dev_out.open("w", encoding="utf-8") as fdev,
        dev_meta_out.open("w", encoding="utf-8") as fdev_meta,
    ):
        for line in fin:
            row = json.loads(line)
            split = row["split"]
            if split == "test":
                stats["test_skipped"] += 1
                continue
            if split not in ("train", "dev"):
                raise ValueError(f"Unexpected split: {split!r}")

            sn = int(row["strong_needed"])
            expected_choice = "strong" if sn == 1 else "weak"
            trunc_msg, was_trunc, orig_toks, final_toks = truncate_message(
                row["message"], tok, state_budget
            )

            laya_row = {
                "state": trunc_msg,
                "questions": questions,
                "expected": {qname: expected_choice},
            }

            stats[split]["count"] += 1
            stats[split]["strong_needed_1"] += sn
            if was_trunc:
                stats[split]["truncated"] += 1

            if split == "train":
                ftrain.write(json.dumps(laya_row, ensure_ascii=False) + "\n")
            else:
                fdev.write(json.dumps(laya_row, ensure_ascii=False) + "\n")
                fdev_meta.write(
                    json.dumps(
                        {
                            "item_id": row["item_id"],
                            "group": row["group"],
                            "source": row["source"],
                            "weak_correct": int(row["weak_correct"]),
                            "strong_correct": int(row["strong_correct"]),
                            "strong_needed": sn,
                            "truncated": was_trunc,
                            "orig_tokens": orig_toks,
                            "final_tokens": final_toks,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    summary_path = out_dir / "prep_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Laya train/dev JSONL files (excludes test).")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--question-config", type=Path, default=DEFAULT_QUESTION_CONFIG)
    ap.add_argument("--model-dir", type=str, default=None)
    args = ap.parse_args()

    stats = prepare_splits(
        input_path=args.input,
        out_dir=args.out_dir,
        question_config_path=args.question_config,
        model_dir=args.model_dir,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
