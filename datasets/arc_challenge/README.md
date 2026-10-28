# ARC-Challenge Supervision Data Pipeline for Laya Router

This directory contains documentation and pipeline specifications for the **ARC-Challenge Answer Generation and Correctness-Labelling Pipeline**.

The objective of this pipeline is to generate binary supervision labels ($y \in \{0, 1\}$) indicating whether the small language model (**`qwen2.5:1.5b`**) correctly answers multiple-choice science questions from the **ARC-Challenge** benchmark.

---

## 1. Dataset Provenance & Splits

- **Source:** Hugging Face [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc)
- **Configuration:** `ARC-Challenge`
- **Target Model:** `qwen2.5:1.5b` via local Ollama HTTP API (`http://localhost:11434`)
- **Generation Parameters:** `temperature: 0.0`, `num_predict: 512`, `num_ctx: 2048`

### Official Splits & Counts

| Split | Examples | Primary Purpose in EL-3 |
|---|---:|---|
| **`train`** | **1,119** | Supervision training examples for Laya Router |
| **`validation`** | **299** | Model checkpoint selection & hyperparameter tuning |
| **`test`** | **1,172** | Held-out evaluation (zero-leakage testing) |
| **Total** | **2,590** | Complete ARC-Challenge science benchmark |

> [!NOTE]
> Questions, choices, and answer keys are strictly partitioned into separate files per split to prevent data contamination and test leakage.

---

## 2. Multiple-Choice Normalization

- **Choice Canonicalization:**
  ARC questions predominantly use letters (`A`, `B`, `C`, `D`, `E`), but some questions use numbers (`1`, `2`, `3`, `4`). The pipeline maps `1 -> A`, `2 -> B`, `3 -> C`, `4 -> D`, and `5 -> E` into `canonical_gold_choice`, while preserving the raw `raw_gold_choice` and original choice labels in every record for auditing.
- **Independent Context:**
  Each question is prompted independently with a 1-shot science demonstration. No conversation history or KV context leaks across questions.

---

## 3. Directory Structure & Scripts

```
datasets/arc_challenge/
├── README.md               # Dataset documentation and runbook
└── scripts/
    ├── __init__.py
    ├── utils.py            # ARC prompt construction, choice canonicalization, extractors
    ├── prepare_dataset.py  # Download and standardize splits from Hugging Face
    ├── generate_answers.py # Ollama generation with concurrency and resume support
    ├── evaluate_answers.py # Multiple-choice extractor & correctness labeller
    └── run_pipeline.py     # Unified CLI orchestrator (--prepare, --pilot, --full, --audit)
```

---

## 4. Data Schema (JSONL)

Every record is stored as a single JSON object per line:

| Field | Type | Description |
|---|---|---|
| `example_id` | `str` | e.g. `arc_challenge_train_00042` |
| `original_id` | `str` | Original dataset ID (e.g. `Mercury_SC_415702`) |
| `split_index` | `int` | Zero-based index within the split |
| `split` | `str` | Provenance split (`train`, `validation`, `test`) |
| `question` | `str` | Science question text |
| `choices` | `list` | Standardized choices `[{'label': 'A', 'text': '...', 'original_label': '1'}]` |
| `raw_gold_choice` | `str` | Verbatim raw answer key (e.g. `'1'` or `'A'`) |
| `canonical_gold_choice` | `str` | Normalized gold choice letter (`'A'`, `'B'`, `'C'`, `'D'`, `'E'`) |
| `formatted_prompt` | `str` | Standardized multiple-choice prompt presented to model |
| `model_name` | `str` | Target model: `qwen2.5:1.5b` |
| `temperature` | `float` | `0.0` (deterministic) |
| `raw_model_response` | `str \| null` | Full verbatim model response from Ollama |
| `generation_status` | `str` | `'success'`, `'timeout'`, `'http_error'`, `'connection_error'` |
| `latency_seconds` | `float` | Request duration in seconds |
| `eval_count` | `int` | Number of tokens generated |
| `tokens_per_second` | `float` | Generation rate on GPU |
| `extracted_predicted_choice` | `str \| null` | Extracted answer choice letter (`'A'`, `'B'`, `'C'`, `'D'`, `'E'`) |
| `extraction_method` | `str` | `'hash_delimiter'`, `'latex_boxed'`, `'conclusion_phrase'`, `'last_line_standalone'` |
| `correctness_label` | `int \| null` | Binary label: `1` (match), `0` (mismatch), `null` (failed) |
| `evaluation_status` | `str` | `'correct'`, `'incorrect'`, `'parse_failed'`, `'generation_failed'` |
| `requires_manual_review` | `bool` | Flagged if fallback parsing or ambiguous matching was used |

---

## 5. Usage Commands

All commands should be executed with the repository's `.venv` environment active.

### 1. Download & Standardize All Splits
Downloads the official dataset and creates `arc_challenge_train.jsonl`, `arc_challenge_validation.jsonl`, and `arc_challenge_test.jsonl`:
```powershell
.\.venv\Scripts\python.exe datasets/arc_challenge/scripts/run_pipeline.py --prepare
```

### 2. Run Pilot Generation (20 Examples)
```powershell
.\.venv\Scripts\python.exe datasets/arc_challenge/scripts/run_pipeline.py --pilot --concurrency 2
```

Outputs:
- Answers: `data/arc_challenge/pilot_answers.jsonl`
- Evaluation: `data/arc_challenge/pilot_evaluated.jsonl`

### 3. Run Full Generation (Train Split: 1,119 Examples)
```powershell
.\.venv\Scripts\python.exe datasets/arc_challenge/scripts/run_pipeline.py --full --split train --yes --concurrency 2
```

Outputs:
- Answers: `data/arc_challenge/arc_challenge_train_answers.jsonl`
- Evaluation: `data/arc_challenge/arc_challenge_train_evaluated.jsonl`

### 4. Audit Evaluated Records
```powershell
.\.venv\Scripts\python.exe datasets/arc_challenge/scripts/run_pipeline.py --audit --eval-file data/arc_challenge/arc_challenge_train_evaluated.jsonl
```

---

## 6. Git Tracking Policy

In accordance with project constraints, generated `.jsonl` files are excluded from Git via `.gitignore`. Only scripts and documentation are committed.
