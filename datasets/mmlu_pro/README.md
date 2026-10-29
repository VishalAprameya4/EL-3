# MMLU-Pro — Router Supervision Record

## Role in Laya

MMLU-Pro contributes multidisciplinary knowledge and reasoning questions, widening the router's supervision beyond grade-school mathematics and science. Each question is answered by Qwen2.5-1.5B; a dataset-specific evaluator extracts the selected option and compares it with the gold choice.

## Architecture flow

```text
MMLU-Pro selected questions (7,000)
                 |
                 v
        Qwen2.5-1.5B inference
                 |
                 v
        Raw response records
                 |
                 v
     Option extraction and validation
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

The extractor supports answer labels A–J and avoids treating ordinary occurrences of the English words “a” or “I” as answers. Ambiguous or missing final choices are assigned `null`, not incorrectly labeled as `0`.

- `1`: extracted option matches the gold answer.
- `0`: a valid option was extracted but is incorrect.
- `null`: generation or extraction did not produce a reliable answer; excluded from binary supervised training.

## Dataset provenance and boundaries

The Hugging Face version used in this project exposes a 12,032-question test split and a 70-question validation split, with no conventional training split.

For router supervision, the project selected the first 7,000 examples of the official test split (indices `[0, 7000)`). The remaining 5,032 examples (indices `[7000, 12032)`) are a disjoint **custom held-out subset**. Because part of the official test split has been repurposed for training, neither this subset nor the project result should be described as an untouched official MMLU-Pro test evaluation.

## Work completed

- Prepared the MMLU-Pro validation and test records.
- Completed and evaluated a 20-question pilot on validation.
- Completed Qwen2.5-1.5B inference and evaluation on all 70 validation questions.
- Completed inference on the selected 7,000 test-split questions and verified 7,000 corresponding evaluated records.
- Audited the selected subset for JSONL validity, unique IDs, required fields, and question-to-answer alignment.
- Verified labels for the selected subset: 1,962 correct, 4,292 incorrect, and 746 unparseable (`null`).

The 7,000-question run generated 7,000 raw-answer records and 7,000 evaluated records. The 746 unparseable outputs are preserved for audit and excluded from the binary supervised pool.

## Current status

**Selected-subset inference and label generation: complete.** After excluding `null` labels, 6,254 examples from this subset are usable for binary supervision. The 70-question validation results are useful as a small diagnostic set, but are too small to be treated as a broad standalone benchmark.

Laya training, confidence calibration, and routing evaluation remain downstream steps. Generated JSONL data stays outside version control; this document records provenance, architecture, and progress.
