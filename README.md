# Laya Correctness Router

## Project goal

Laya is being explored as a correctness router for a small language model. The small model answers an input first; a learned decision model estimates whether that answer is likely to be correct. High-confidence cases can use the small model, while uncertain cases can be escalated to a larger fallback model.

The current data-generation stage builds supervision for that decision: each question is answered by Qwen2.5-1.5B, the answer is compared with the dataset's gold answer, and a correctness label is produced.

## Current architecture

```text
Benchmark question
      |
      v
Qwen2.5-1.5B (small model)
      |
      v
Raw answer + generation metadata
      |
      v
Dataset-specific answer extraction and gold comparison
      |
      v
Correctness label: 1 / 0 / null
      |
      v
Laya correctness predictor
      |
      +---- predicted confidence above threshold --> use small model
      |
      +---- predicted confidence below threshold --> fallback to larger model
```

- `1`: the small model's extracted answer matches the gold answer.
- `0`: a valid answer was extracted, but it does not match the gold answer.
- `null`: the response could not be reliably evaluated or generation failed. These records are retained for audit and excluded from binary supervised training.

## Dataset coverage and progress

| Dataset | Domain | Inferred examples prepared | Current use |
|---|---|---:|---|
| GSM8K | Grade-school mathematical reasoning | 7,473 training examples | Correctness-label generation completed and audited |
| ARC-Challenge | Multiple-choice science reasoning | 1,119 training examples | Correctness-label generation completed and audited |
| MMLU-Pro | Multidisciplinary knowledge and reasoning | 7,000-question selected subset | Correctness-label generation and audit completed |

The current audited pool contains 15,592 inferred records. Of these, 14,815 have binary labels and 777 have `null` labels and are excluded from supervised training.

| Dataset | Correct (1) | Incorrect (0) | Unusable (null) |
|---|---:|---:|---:|
| GSM8K | 5,464 | 2,004 | 5 |
| ARC-Challenge | 790 | 303 | 26 |
| MMLU-Pro selected subset | 1,962 | 4,292 | 746 |
| **Total** | **8,216** | **6,599** | **777** |

These are labels for Qwen2.5-1.5B on the selected questions, not the expected accuracy of Laya.

## Dataset provenance and evaluation boundaries

- GSM8K supervision was generated from its official training split.
- ARC-Challenge supervision was generated from its official training split.
- MMLU-Pro does not provide a conventional training split in the version used here. The selected 7,000 questions were taken from the beginning of its 12,032-question test split.
- Consequently, those 7,000 MMLU-Pro questions are training data for this project and must not be reported as held-out benchmark evaluation. The remaining 5,032 form a custom disjoint subset, not an untouched official test set.
- The official GSM8K and ARC-Challenge test splits are intended to remain held out for later evaluation.

## Repository organization

- `datasets/gsm8k/`: GSM8K preparation, generation, answer evaluation and dataset-specific notes.
- `datasets/arc_challenge/`: ARC-Challenge preparation, generation, answer evaluation and dataset-specific notes.
- `datasets/mmlu_pro/`: MMLU-Pro preparation, generation, answer evaluation and dataset-specific notes.
- `shared/`: utilities shared by the dataset pipelines.
- `data/`: locally generated and prepared JSONL artifacts; these are excluded from Git.

Each dataset pipeline preserves raw model responses and evaluation metadata so that labels can be inspected and reproduced.

## Work completed and next stage

1. Standardized three benchmark datasets into a dataset-centric repository layout.
2. Generated Qwen2.5-1.5B answers on the selected supervision questions.
3. Compared extracted answers with gold answers and assigned `1`, `0`, or `null` labels.
4. Audited record counts, parseability, IDs and question-to-answer alignment.
5. Next: build the reproducible combined Laya training set, train the correctness predictor, calibrate a routing threshold on validation data, and measure calibration and accuracy/cost trade-offs against simple routing baselines.

Training of Laya and the routing evaluation are not represented as completed here until their artifacts and metrics are available.
