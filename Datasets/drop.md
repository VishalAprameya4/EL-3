# DROP

## Overview
DROP is a reading-comprehension benchmark where questions may require discrete reasoning over a passage, including counting and arithmetic.

**Source:** [Hugging Face — DROP](https://huggingface.co/datasets/ucinlp/drop)

## Dataset Statistics

| Split | Examples |
|---|---:|
| Train | 77,400 |
| Validation | 9,535 |
| **Total** | **86,935** |

## Structure
- `section_id`: Passage section identifier.
- `query_id`: Question identifier.
- `passage`: Context passage.
- `question`: Question about the passage.
- `answers_spans`: Structured answer annotations.

## EDA Findings
- Missing values in the inspected training split: 0.
- All training query IDs are unique.
- The training split has 56,335 unique question texts and 5,541 unique passages.
- Multiple questions may share a passage; preserve this relationship when designing future data splits.

## Relevance
Adds reading comprehension and passage-based reasoning tasks. Its structured answer annotations require task-specific normalization for correctness evaluation.
