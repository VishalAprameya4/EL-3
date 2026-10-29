"""Generate greedy GSM8K model answers as resumable JSONL records."""

import argparse
import json
import random
import sys
from pathlib import Path


PROMPT_TEMPLATE = (
    "Solve the following math problem. Show your reasoning and put the final numeric answer in "
    "\\boxed{...}.\n\n"
    "Problem: {question}"
)
PROMPT_VERSION = "gsm8k-boxed-v1"
BATCH_SIZE = 16
MAX_NEW_TOKENS = 512


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
for _module_dir in (REPO_ROOT / "src", SCRIPT_DIR, REPO_ROOT):
    if _module_dir.is_dir():
        sys.path.insert(0, str(_module_dir))

from answer_parsers import gsm8k_number_format, parse_gsm8k_number  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("gsm8k",), required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", required=True, help="Hugging Face model ID")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    return args


def read_existing_item_ids(output_path, split):
    existing_ids = set()
    if not output_path.exists():
        return existing_ids

    with output_path.open(encoding="utf-8") as output_file:
        for line_number, line in enumerate(output_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {output_path}"
                ) from error
            if record.get("split") == split:
                existing_ids.add(record["item_id"])
    return existing_ids


def prompt_for_question(tokenizer, question):
    user_message = PROMPT_TEMPLATE.replace("{question}", question)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_batch(model, tokenizer, questions, torch):
    prompts = [prompt_for_question(tokenizer, question) for question in questions]
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
        )
    prompt_length = encoded["input_ids"].shape[1]
    return tokenizer.batch_decode(
        generated[:, prompt_length:],
        skip_special_tokens=True,
    )


def load_model(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run this labeling script on Colab, not on this Mac.")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer, torch


def main():
    args = parse_args()

    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main")[args.split]
    if args.n > len(dataset):
        raise ValueError(f"Requested {args.n} items, but split {args.split!r} has {len(dataset)}")

    selected_ids = random.Random(args.seed).sample(range(len(dataset)), args.n)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = read_existing_item_ids(output_path, args.split)
    pending_ids = [item_id for item_id in selected_ids if item_id not in existing_ids]

    if not pending_ids:
        print(
            f"Final summary: split={args.split}, requested={args.n}, newly_written=0, "
            f"total_records_for_split={len(selected_ids)}"
        )
        return

    model, tokenizer, torch = load_model(args.model)
    written = 0
    with output_path.open("a", encoding="utf-8") as output_file:
        for batch_start in range(0, len(pending_ids), BATCH_SIZE):
            batch_ids = pending_ids[batch_start : batch_start + BATCH_SIZE]
            questions = [dataset[item_id]["question"] for item_id in batch_ids]
            outputs = generate_batch(model, tokenizer, questions, torch)

            for item_id, question, raw_output in zip(batch_ids, questions, outputs):
                gold = parse_gsm8k_number(dataset[item_id]["answer"])
                prediction = parse_gsm8k_number(raw_output)
                record = {
                    "item_id": item_id,
                    "split": args.split,
                    "question": question,
                    "gold": gold,
                    "raw_output": raw_output,
                    "pred": prediction,
                    "format": gsm8k_number_format(raw_output),
                    "model": args.model,
                    "prompt_version": PROMPT_VERSION,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            written += len(batch_ids)
            print(
                f"Progress: split={args.split}, batch={batch_start // BATCH_SIZE + 1}, "
                f"newly_written={written}/{len(pending_ids)}"
            )

    records = []
    with output_path.open(encoding="utf-8") as output_file:
        for line in output_file:
            if line.strip():
                record = json.loads(line)
                if record.get("split") == args.split and record.get("model") == args.model:
                    records.append(record)
    parseable = [record for record in records if record["gold"] is not None and record["pred"] is not None]
    correct = sum(record["gold"] == record["pred"] for record in parseable)
    accuracy = correct / len(parseable) if parseable else 0.0
    print(
        f"Final summary: split={args.split}, requested={args.n}, newly_written={written}, "
        f"total_records_for_model_and_split={len(records)}, parseable={len(parseable)}, "
        f"correct={correct}, accuracy={accuracy:.4f}"
    )


if __name__ == "__main__":
    main()
