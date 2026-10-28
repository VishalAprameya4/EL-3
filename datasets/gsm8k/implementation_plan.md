# GSM8K Pipeline Implementation Plan — Laya Correctness Router

## 1. Objective

The objective of the GSM8K pipeline is to produce a high-quality, correctness-labelled dataset that teaches the Laya decision model (router) to predict whether the small language model (`Qwen2.5-1.5B-Instruct`) will answer a multi-step mathematical word problem correctly.

Instead of routing every query directly to an expensive frontier model, Laya learns to predict the small model's correctness probability $P(\text{correct} \mid x)$. If this probability exceeds a calibrated routing threshold, the query is served cheaply by the small model. Otherwise, it is escalated to the larger fallback model.

---

## 2. End-to-End Pipeline Architecture

The pipeline consists of four production stages operating strictly on the official GSM8K splits:

```
GSM8K Dataset (Hugging Face)
         │
         ▼
[1. Dataset Ingestion & Slicing]
         │
         ▼
[2. Small-Model Generation (Qwen2.5-1.5B via Ollama)]
         │
         ▼ (answers JSONL)
[3. Multi-Strategy Answer Extraction & Evaluation]
         │
         ▼ (evaluated JSONL)
[4. Supervised Training Data for Laya Router]
```

### Stage 1: Dataset Ingestion & Slicing
- **Source:** Official `openai/gsm8k` (`main` configuration) from Hugging Face.
- **Split Separation:** The official `train` split (7,473 problems) is used for answer generation and router training. The official `test` split (1,319 problems) is strictly held out for final routing benchmark evaluation.
- **Idempotent Identifiers:** Stable example IDs (`gsm8k_train_00000` to `gsm8k_train_07472`) are assigned so interrupted runs can resume without duplicating records.

### Stage 2: Small-Model Answer Generation
- **Target Model:** `qwen2.5:1.5b` served locally via Ollama (`http://localhost:11434`).
- **Inference Configuration:**
  - `temperature: 0.0` (fully deterministic generation).
  - `num_predict: 512` (sufficient token budget for multi-step reasoning).
  - `num_ctx: 2048` (compact context length for fast KV cache allocation).
  - `keep_alive: "60m"` (pins model in VRAM across consecutive requests).
- **Prompt Structure:** Fixed few-shot prompt with worked examples instructing the model to show step-by-step reasoning and conclude with the explicit final answer marker: `#### <number>`.
- **Resilience:** Thread-safe concurrent worker pools, persistent HTTP connection pooling (`urllib3` adapters), exponential backoff retries on transient connection errors, and atomic record appending.

### Stage 3: Answer Extraction & Correctness Evaluation
- **Deterministic Multi-Strategy Extraction:**
  1. Primary: Extract number immediately following `####` (takes last occurrence).
  2. Secondary: Extract content within LaTeX `\boxed{<number>}`.
  3. Tertiary: Extract number from explicit conclusion phrases (`the final answer is ...`, `earned ...`, etc.).
  4. Fallback: Identify conclusion equation or non-intermediate final quantity.
- **Supervision Label Assignment:**
  - `correctness_label = 1` (Correct): Extracted predicted answer matches official gold answer within numerical tolerance ($10^{-6}$).
  - `correctness_label = 0` (Incorrect): Valid prediction extracted, but does not match gold answer.
  - `correctness_label = null` (Unusable): Generation failed or model output was unparseable.
- **Failure Isolation:** Unusable records (`null`) are preserved in logs for auditing but strictly excluded from supervised training to prevent false negative label noise.

---

## 3. How Correctness Labels Train the Laya Router

The output of this pipeline directly forms the supervised training set for the Laya router:

1. **Input Features ($x$):** The original mathematical problem text (optionally augmented with question length, token representations, or domain embeddings).
2. **Target Label ($y$):** Binary correctness indicator $y \in \{0, 1\}$.
   - $y = 1$: Small model answered correctly.
   - $y = 0$: Small model answered incorrectly.

### Router Training Workflow
- **Loss Function:** Binary cross-entropy with calibration to output well-calibrated probabilities $\hat{p} = P(y = 1 \mid x)$.
- **Threshold Calibration:** On a held-out validation subset, evaluate different decision thresholds $\tau \in [0, 1]$.
  - If $\hat{p} \ge \tau$: Route to small model (cost = 1x).
  - If $\hat{p} < \tau$: Route to large fallback model (cost = 10x-50x).
- **Evaluation Metric:** Pareto frontier of Accuracy vs. Compute Cost compared to baseline routers (Always-Small, Always-Large, and Random Routing).

---

## 4. Dataset & File Conventions

All generated files and scripts follow standardized dataset-centric locations:

| Component | Path | Description |
|---|---|---|
| Pipeline Orchestrator | `datasets/gsm8k/scripts/run_pipeline.py` | Unified CLI runner supporting `--pilot`, `--full`, `--audit` |
| Answer Generator | `datasets/gsm8k/scripts/generate_answers.py` | Ollama generation with concurrency and resume support |
| Answer Evaluator | `datasets/gsm8k/scripts/evaluate_answers.py` | Correctness evaluation and label generation |
| Utilities | `datasets/gsm8k/scripts/utils.py` | Math prompt construction and regex extractors |
| Generated Answers | `data/gsm8k/gsm8k_train_answers.jsonl` | Raw model outputs with generation metadata |
| Evaluated Records | `data/gsm8k/gsm8k_train_evaluated.jsonl` | Laya supervision labels ($y \in \{0, 1, \text{null}\}$) |

---

## 5. Execution Guide

```bash
# 1. Run a 20-example pilot and audit sample predictions
python datasets/gsm8k/scripts/run_pipeline.py --pilot

# 2. Run / Resume full generation on GSM8K train split (7,473 examples)
python datasets/gsm8k/scripts/run_pipeline.py --full --yes --concurrency 2

# 3. Audit an existing evaluated dataset
python datasets/gsm8k/scripts/run_pipeline.py --audit --eval-file data/gsm8k/gsm8k_train_evaluated.jsonl
```
