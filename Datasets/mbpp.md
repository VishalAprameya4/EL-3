# MBPP

## Overview
MBPP (Mostly Basic Python Problems) is a benchmark of Python programming problems with reference solutions and tests.

**Source:** [Hugging Face — MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)

## Dataset Statistics

| Split | Examples |
|---|---:|
| Train | 374 |
| Validation | 90 |
| Test | 500 |
| Prompt | 10 |
| **Total** | **974** |

## Structure
- `task_id`: Problem identifier.
- `text`: Programming task description.
- `code`: Reference solution.
- `test_list`: Tests for the solution.
- `test_setup_code`: Optional setup code.
- `challenge_test_list`: Additional challenge tests.

## EDA Findings
- Missing values in the inspected training split: 0.
- All training task IDs, task descriptions, and reference-code entries are unique.

## Relevance
Adds Python coding tasks. Model correctness can be assessed by executing generated code against appropriate tests in a safe environment.
