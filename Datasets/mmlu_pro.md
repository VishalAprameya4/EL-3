# MMLU-Pro

## Overview
MMLU-Pro is a multidisciplinary knowledge and reasoning benchmark covering subjects such as mathematics, physics, chemistry, law, economics, biology, and computer science.

**Source:** [Hugging Face — MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)

## Dataset Statistics

| Split | Examples |
|---|---:|
| Test | 12,032 |
| Validation | 70 |
| **Total** | **12,102** |

## Structure
- `question_id`: Question identifier.
- `question`: Question text.
- `options`: List of answer choices.
- `answer`: Correct option label.
- `answer_index`: Zero-based correct-option index.
- `cot_content`: Reasoning content, when provided.
- `category`: Subject category.
- `src`: Source identifier.

## EDA Findings
- Missing values in the inspected splits: 0.
- Test split contains 231 duplicate question texts.
- Most test examples have 10 answer choices.
- The loaded version exposes test and validation splits, but no train split.

## Relevance
Provides broad subject coverage. The loaded configuration and duplicate questions need further review before selecting it for training or evaluation.
