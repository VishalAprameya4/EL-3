# GSM8K — Router Supervision Record

## Role in Laya

GSM8K supplies multi-step grade-school mathematics questions for learning when Qwen2.5-1.5B is likely to answer correctly. Each question is run through the small model, and its response is compared with the official answer to create a correctness target for the Laya router.

## Architecture flow

```text
GSM8K official train split (7,473)
              |
              v
      Qwen2.5-1.5B inference
              |
              v
      Raw response records
              |
              v
   Final-answer extraction
              |
              v
      Gold-answer comparison
              |
              v
       Correctness label
       1 / 0 / null
              |
              v
      Laya router dataset
```

- `1`: extracted answer matches the gold answer.
- `0`: an answer was extracted but does not match.
- `null`: the answer could not be evaluated reliably; excluded from binary supervised training.

The generation and evaluation logic is in `scripts/`. Shared Ollama and JSONL functionality lives in the repository-level `shared/` package.

## Work completed

- Used the official `openai/gsm8k` `main` configuration and its 7,473-example training split.
- Completed Qwen2.5-1.5B answer generation and correctness evaluation.
- Audited all 7,473 evaluated records for JSONL validity, unique IDs, required fields, and question-to-answer alignment.
- Verified the resulting labels: 5,464 correct, 2,004 incorrect, and 5 unparseable (`null`).
- The official 1,319-example test split remains separate from the inference data used for router supervision.

## Current status

**Qwen inference and label generation: complete.** The evaluated training records are ready to be combined with the other benchmark datasets after excluding `null` labels. Laya training and router performance evaluation are separate downstream stages and are not claimed as completed here.

Generated JSONL data stays outside version control; this directory records the pipeline's purpose, architecture, and progress.
