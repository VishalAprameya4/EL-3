# FinQA Dataset — Routing Pipeline

Source: https://github.com/czyssrs/FinQA  
Paper: "FinQA: A Dataset of Numerical Reasoning over Financial Data" (EMNLP 2021)

## Splits
| Split | Count |
|---|---|
| Train | 6,251 |
| Dev | 883 |
| Test | 1,147 |

## Usage in this project

We use FinQA to generate **correctness routing labels**:
- Run Qwen2.5-1.5B (weak) on each question → check answer → `weak_correct`
- Run Qwen2.5-7B (strong) on same question → check answer → `strong_correct`
- Train Laya router on `weak_correct` label (train split)
- Calibrate threshold on dev split
- Evaluate routing on test split (once only, after freeze commit)

## Data location
Raw JSON files: `../../Datasets/FinQA/dataset/`
Routing labels (git-ignored): `results/routing_labels.csv`
