# ARC-Challenge — Router Supervision Record

## Role in Laya

ARC-Challenge contributes multiple-choice science questions. It broadens the router's supervision beyond mathematics by recording whether Qwen2.5-1.5B selects the official answer correctly.

## Architecture flow

```text
ARC-Challenge official train split (1,119)
                  |
                  v
         Qwen2.5-1.5B inference
                  |
                  v
         Raw response records
                  |
                  v
       Choice extraction and normalization
                  |
                  v
         Gold-choice comparison
                  |
                  v
           Correctness label
             1 / 0 / null
                  |
                  v
          Laya router dataset
```

The evaluator canonicalizes answer-choice labels before comparing the prediction with `canonical_gold_choice`. Numeric and letter choice formats are normalized consistently.

- `1`: predicted choice matches the gold choice.
- `0`: a valid choice was extracted but is incorrect.
- `null`: no reliable answer could be extracted; excluded from binary supervised training.

## Dataset splits

| Official split | Examples | Use in this work |
|---|---:|---|
| Train | 1,119 | Qwen inference and router supervision |
| Validation | 299 | Reserved for later tuning and validation |
| Test | 1,172 | Held out for benchmark evaluation |

## Work completed

- Prepared the official `allenai/ai2_arc` `ARC-Challenge` configuration.
- Completed Qwen2.5-1.5B inference and correctness evaluation on all 1,119 training questions.
- Audited record counts, IDs, required fields, and question-to-answer alignment.
- Verified the evaluated labels: 790 correct, 303 incorrect, and 26 unparseable (`null`).
- Preserved the raw answers, evaluated records, prepared validation/test splits, and pilot artifacts locally. Generated JSONL files are excluded from Git.

## Current status

**Train-split inference and label generation: complete.** The 1,119 evaluated records can be included in the combined router-supervision pool after excluding `null` labels. Full validation inference, held-out test evaluation, Laya training, and router performance evaluation are separate pending stages.

Pipeline implementation is under `scripts/`; common Ollama and JSONL logic is provided by the repository-level `shared/` package.
