"""
Phase 3 — FinQA Data Loader & Prompt Builder
Loads raw FinQA JSON, builds prompts for Qwen inference,
and writes a flat JSONL ready for the inference script.

Usage:
    python datasets/finqa/scripts/prepare_dataset.py \
        --data_dir Datasets/FinQA/dataset \
        --out_dir  datasets/finqa/results \
        --split    train          # train | dev | test
        --max_items 500           # optional cap (omit for full split)
"""

import argparse
import json
import os
import re

PROMPT_TEMPLATE = """\
You are a financial analyst. Answer the following question based on the context provided.
Give ONLY the final numeric answer (a single number). Do not explain.

Context:
{context}

Question: {question}

Answer:"""


def build_context(row: dict) -> str:
    """Flatten pre_text, table, post_text into a readable context string."""
    parts = []

    # Pre-text paragraphs
    for para in row.get("pre_text", []):
        para = para.strip()
        if para:
            parts.append(para)

    # Table — render as pipe-separated rows
    table = row.get("table", [])
    if table:
        table_lines = []
        for tr in table:
            table_lines.append(" | ".join(str(cell).strip() for cell in tr))
        parts.append("\n".join(table_lines))

    # Post-text paragraphs
    for para in row.get("post_text", []):
        para = para.strip()
        if para:
            parts.append(para)

    return "\n\n".join(parts)


def normalize_answer(raw: str) -> str:
    """
    Strip units, commas, percent signs, dollar signs from a gold answer
    so we can compare it numerically.
    Returns the cleaned string (may still need float() to compare).
    """
    raw = str(raw).strip().lower()
    # Remove common suffixes: %, $, million, billion, thousand, usd, ...
    raw = re.sub(r"[,%$]", "", raw)
    raw = re.sub(r"\s*(million|billion|thousand|mn|bn|k)\b", "", raw)
    raw = raw.strip()
    return raw


def load_split(data_dir: str, split: str) -> list:
    fname = os.path.join(data_dir, f"{split}.json")
    with open(fname, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_items(rows: list, max_items: int | None) -> list:
    items = []
    for row in rows:
        if max_items and len(items) >= max_items:
            break
        qa = row.get("qa", {})
        question = qa.get("question", "").strip()
        gold_answer = normalize_answer(qa.get("answer", ""))
        if not question or not gold_answer:
            continue
        context = build_context(row)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        items.append({
            "id": row.get("id", ""),
            "question": question,
            "gold_answer": gold_answer,
            "prompt": prompt,
        })
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="Datasets/FinQA/dataset")
    parser.add_argument("--out_dir", default="datasets/finqa/results")
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--max_items", type=int, default=None,
                        help="Cap on number of items (for quick testing)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading {args.split} split from {args.data_dir} ...")
    rows = load_split(args.data_dir, args.split)
    print(f"  Raw rows: {len(rows)}")

    items = build_items(rows, args.max_items)
    print(f"  Items after filtering: {len(items)}")

    out_path = os.path.join(args.out_dir, f"{args.split}_prompts.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")

    print(f"  Written to {out_path}")
    print(f"\nSample prompt (first item):\n{'='*60}")
    print(items[0]["prompt"][:800])
    print(f"\nGold answer: {items[0]['gold_answer']}")


if __name__ == "__main__":
    main()
