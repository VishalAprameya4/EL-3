"""
Phase 3 — Qwen Inference via Ollama
Runs either weak (Qwen2.5-1.5B) or strong (Qwen2.5-7B) model
on the prepared JSONL prompts and saves raw responses.

Usage:
    python datasets/finqa/scripts/generate_answers.py \
        --prompts  datasets/finqa/results/train_prompts.jsonl \
        --model    weak           # weak | strong
        --out_dir  datasets/finqa/results \
        --batch_size 1            # Ollama is sequential; keep at 1

Ollama must be running: `ollama serve`
Models must be pulled:
    ollama pull qwen2.5:1.5b
    ollama pull qwen2.5:7b
"""

import argparse
import json
import os
import time
import requests

MODELS = {
    "weak":   "Qwen3.5:2B",
    "strong": "llama3.1:8b",
}

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

SYSTEM_MSG = (
    "/no_think\n"   # Disable Qwen3.5 thinking mode — answer directly
    "You are a financial analyst. "
    "When given a question and financial context, answer with ONLY the final numeric answer. "
    "No explanation. No units. No working. Just the number."
)


def extract_final_number(text: str) -> str:
    """Pull the last standalone number from text — handles thinking-model leakage."""
    import re
    # Remove formatting
    text = re.sub(r"[,$%*_]", "", text)
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    return matches[-1] if matches else text.strip()


def call_ollama(prompt: str, model: str, timeout: int = 180) -> str:
    """Use the chat endpoint so context length is handled correctly."""
    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 512,
            "num_ctx": 4096,        # explicit context window
        },
        "messages": [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user",   "content": prompt},
        ],
    }
    try:
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {})
        content = msg.get("content", "").strip()

        # Fallback: if content empty, extract from thinking field
        if not content:
            thinking = msg.get("thinking", "")
            if thinking:
                content = extract_final_number(thinking)

        return content
    except Exception as e:
        return f"ERROR: {e}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True,
                        help="Path to *_prompts.jsonl from prepare_dataset.py")
    parser.add_argument("--model", default="weak", choices=["weak", "strong"])
    parser.add_argument("--out_dir", default="datasets/finqa/results")
    parser.add_argument("--resume", action="store_true",
                        help="Skip items already in output file")
    args = parser.parse_args()

    model_tag = MODELS[args.model]
    split = os.path.basename(args.prompts).replace("_prompts.jsonl", "")
    out_path = os.path.join(args.out_dir, f"{split}_{args.model}_raw.jsonl")

    # Load already-done IDs if resuming
    done_ids = set()
    if args.resume and os.path.exists(out_path):
        with open(out_path, "r") as f:
            for line in f:
                row = json.loads(line)
                done_ids.add(row["id"])
        print(f"Resuming — {len(done_ids)} items already done")

    # Load prompts
    with open(args.prompts, "r") as f:
        items = [json.loads(l) for l in f]

    todo = [it for it in items if it["id"] not in done_ids]
    print(f"Model: {model_tag} | Items to run: {len(todo)}")

    os.makedirs(args.out_dir, exist_ok=True)

    with open(out_path, "a", encoding="utf-8") as out_f:
        for i, item in enumerate(todo):
            t0 = time.time()
            response = call_ollama(item["prompt"], model_tag)
            elapsed = time.time() - t0

            record = {
                "id":           item["id"],
                "question":     item["question"],
                "gold_answer":  item["gold_answer"],
                "raw_response": response,
                "latency_s":    round(elapsed, 3),
                "model":        model_tag,
            }
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()

            if (i + 1) % 50 == 0 or i == 0:
                print(f"  [{i+1}/{len(todo)}] id={item['id']} | "
                      f"latency={elapsed:.1f}s | response={response[:60]!r}")

    print(f"\nDone. Output: {out_path}")


if __name__ == "__main__":
    main()
