# ARC-Challenge

## Overview
The AI2 Reasoning Challenge (ARC) contains science questions in multiple-choice format. ARC-Challenge is intended to focus on more challenging science questions.

**Source:** [Hugging Face — ARC](https://huggingface.co/datasets/allenai/ai2_arc)

**Configuration:** `ARC-Challenge`

## Dataset Statistics

| Split | Examples |
|---|---:|
| Train | 1,119 |
| Validation | 299 |
| Test | 1,172 |
| **Total** | **2,590** |

## Structure
- `id`: Question identifier.
- `question`: Science question.
- `choices`: Nested answer-choice texts and labels.
- `answerKey`: Correct answer label.

## EDA Findings
- Missing values in the training split: 0.
- Most training examples contain four choices; one has three and one has five.
- Answer keys include letters and some numeric strings, which require careful normalization.

## Relevance
Adds science reasoning and multiple-choice questions to the candidate dataset collection.
