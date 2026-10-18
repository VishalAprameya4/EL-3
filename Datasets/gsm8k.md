# GSM8K

## Overview
GSM8K (Grade School Math 8K) is a dataset of grade-school mathematical word problems with worked solutions. It is used to study multi-step mathematical reasoning.

**Source:** [Hugging Face — GSM8K](https://huggingface.co/datasets/openai/gsm8k)

## Dataset Statistics

| Split | Examples |
|---|---:|
| Train | 7,473 |
| Test | 1,319 |
| **Total** | **8,792** |

## Structure
- `question`: Mathematical word problem.
- `answer`: Worked solution ending with the final answer, marked by `####`.

## EDA Findings
- Inspected the training split.
- Missing values in the training split: 0.
- Exact duplicate questions in the training split: 0.
- Mean question length: approximately 235 characters.
- Mean answer length: approximately 287 characters.

## Relevance
Provides mathematical reasoning prompts for future experiments that predict whether a small language model can answer correctly.
