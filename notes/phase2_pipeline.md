# Phase 2 labeling pipeline

The GSM8K labeling script uses this fixed prompt template (`gsm8k-boxed-v1`):

```text
Solve the following math problem. Show your reasoning and put the final numeric answer in \boxed{...}.

Problem: {question}
```

The script uses greedy decoding (`do_sample=False`) with a maximum of 512 new tokens, batches of 16, left padding, and the selected model's chat template. It uses bf16 when CUDA supports it and fp16 otherwise. Dataset rows are selected by `random.Random(seed).sample`; each output stores the original split row index as `item_id`. JSONL output can resume by skipping item IDs already present. Predictions and gold answers are parsed by `src/answer_parsers.py`.

This is a pipeline specification only. No model was run as part of preparing it; labeled data and hand-check results are not yet available.
