<div align="center">

# EL-3 · RouteLLM-Style Router Prototype

**A small-model / large-model routing study, plus a local interactive demo.**

[![Quick start](https://img.shields.io/badge/Quick%20start-Run%20the%20demo-167d78?style=for-the-badge)](#live-demo)
[![How it works](https://img.shields.io/badge/How%20it%20works-Concepts-20334f?style=for-the-badge)](#how-the-evaluated-router-works)
[![Results](https://img.shields.io/badge/Results-Held--out%20evaluation-d88b4c?style=for-the-badge)](#held-out-results)
[![Slides](https://img.shields.io/badge/Slides-Open%20presentation-6c5ce7?style=for-the-badge)](presentation/RouteLLM_Style_Router_Prototype.pptx)
[![Progress report](https://img.shields.io/badge/Progress-Read%20report-50749a?style=for-the-badge)](docs/progress_phase_2.md)

**Project:** EL-3 · **Evaluation dataset:** GSM8K pilot · **Framework:** RouteLLM 0.2.0

</div>

> **Credit and scope.** This project is a scaled-down reimplementation inspired by the [RouteLLM framework from lm-sys](https://github.com/lm-sys/RouteLLM). RouteLLM supplies the routing concept in Phase 2, while Phase 3 fine-tunes [Laya](https://github.com/NandhaKishorM/laya) (`0.5.6`) on correctness labels for `qwen2.5:1.5b` vs `qwen2.5:7b`. This is **not** a reproduction of RouteLLM's published results.

---

## Phase 3 Status & Handover (Training & Held-Out Test Evaluation Complete)

Phase 3 Laya training, dev calibration, threshold fitting, option-order flip test, and the **single held-out test evaluation (900 items)** are complete on branch `phase3`.

### Held-Out Test Results (900 items — `scripts/evaluate_test.py`)

| Target Share | Always Weak | Random (Expected) | **Laya (`seed0`)** | TF-IDF + LR | Oracle | Laya Realized Share | Share Error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **25%** | 29.56% | 37.36% | **42.33%** (`+4.97 pp` vs rand) | **44.11%** | 65.78% | 24.33% | 0.67 pp |
| **50%** | 29.56% | 45.17% | **49.00%** (`+3.83 pp` vs rand) | **51.22%** | 65.78% | 46.67% | 3.33 pp |
| **75%** | 29.56% | 52.97% | **54.33%** (`+1.36 pp` vs rand) | **55.89%** | 65.78% | 71.00% | 4.00 pp |

- **AUROC (`strong_needed`):** Laya `0.6296` vs TF-IDF + LR `0.6665` (`always_strong` = `60.78%`).
- **Pass Mark (a) — Decisions:** **Fail** (Laya beats Random at 25% and 50% with 95% CI > 0, but trails TF-IDF + LR by 1.56–2.22 pp across 25/50/75%).
- **Pass Mark (b) — Calibration:** **Pass** (all realized strong shares within ±5 pp of target: 0.67–4.00 pp).
- **Pass Mark (c) — Overhead (GPU):** **Pass** (Laya median **19.32 ms** on RTX 5060 CUDA vs `qwen2.5:1.5b` median **360.0 ms** → **5.37% ≤ 10%**; CPU latency from `Notes/run_log.md` is ~132–182 ms).
- **By-group routing (@50% target):** `facts` 22.8% strong (`30.4%` acc), `maths` 71.4% strong (`67.0%` acc), `knowledge` 41.6% strong (`40.3%` acc), `finance` 50.9% strong (`58.4%` acc). Full breakdown saved in git-ignored `artifacts/laya_router/test_evaluation.json`.

### What has been done
1. **Dataset audit & grading fix (`g2`):**
   - Validated `data/labels/labels.jsonl` (5,997 rows: 4,193 train / 904 dev / 900 test) against frozen `data/labels/splits.json`.
   - Ran a 100-question AI-assisted audit on TRAIN items (`data/labels/ai_label_audit.csv`, 95/100 exact agreement; 97/100 on `strong_needed`).
   - Fixed a systematic `unwrap()` trailing-period-after-delimiter bug in `scripts/grade_answers.py` (`GRADER_VERSION = "g2"`), added regression tests in `tests/test_grading.py`, and regenerated `graded.jsonl` + `labels.jsonl` using the frozen `splits.json`.
2. **Frozen router question & shared truncation:**
   - Saved the exact 2-option `choice` prompt in `config/router_question.json` (`v1`).
   - Implemented shared deterministic head+tail truncation in `scripts/router_utils.py` (`truncate_message()`, exact state budget **432 tokens** out of `max_len=512`). Both training prep and runtime `route()` **must** use `config/router_question.json` and `truncate_message()`.
3. **3-seed full fine-tuning (`convaiinnovations/laya` @ `246177e5cb70334c9831c0730864a93c836aac8f`):**
   - Trained seeds `0, 1, 2` on `train.jsonl` (4,193 items, 4 epochs, RLCD loss, `freeze_encoder=False`, `micro_batch=4`, `grad_accum=16`, effective batch `64`, `bf16`, gradient checkpointing, `shuffle_options=("choice",)`).
   - Evaluated & calibrated on `dev.jsonl` (904 items) using raw pre-softmax logits (`laya.train.calibration_records` + `laya.fit_temperature_map`, `T = 5.0` clamped at `TEMP_MAX`).

| Seed (dev, 904 items) | Mean Routed Acc @25/50/75% | Routed Acc @25 / @50 / @75% | Realized Strong Share | AUROC | Class Acc | ECE (before → after) | Flip Rate (@t50) | Collapsed? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`seed0` (Selected Best)** | **51.18%** | **43.9% / 52.1% / 57.5%** | 25.0% / 49.9% / 75.1% | **0.6643** | **66.70%** | 0.3261 → 0.2702 | 12.28% (111/904) | No |
| `seed1` | 50.92% | 43.9% / 51.4% / 57.4% | 25.0% / 50.0% / 74.9% | 0.6487 | 66.15% | 0.3300 → 0.2498 | 9.62% (87/904) | No |
| `seed2` | 51.03% | 45.2% / 51.8% / 56.1% | 25.0% / 50.0% / 75.4% | 0.6522 | 66.37% | 0.3194 → **0.2281** | **7.85%** (71/904) | No |

*(Dev baselines: Always Weak `31.31%`, Always Strong `61.06%`, Oracle `66.15%`, Random `@25/50/75%` = `38.74% / 46.18% / 53.62%`.)*

- **Dev thresholds (`artifacts/laya_router/thresholds.json`, from `seed0`):**
  `{"0.10": 0.991988, "0.25": 0.802509, "0.50": 0.052775, "0.75": 0.030398, "0.90": 0.015906}`
- **Tests passing:** `tests/test_grading.py` (41/41), `tests/test_truncation.py` (4/4), `tests/test_evaluation.py` (4/4).

### Handover artifacts (git-ignored — share `artifacts/laya_router/` directly)
- `artifacts/laya_router/best/` — best checkpoint (`seed0`) with dev-fitted `temperature: [5.0, 1.0, 1.0]` installed in `rl_agent_config.json`; loadable via `laya.load("artifacts/laya_router/best")`.
- `artifacts/laya_router/thresholds.json` — target strong-share thresholds (`Notes/interfaces.md` §3).
- `artifacts/laya_router/calibration.json` — temperature & ECE details.
- `artifacts/laya_router/training_report.json` — full per-seed loss curves, metrics, and selection rationale.
- `artifacts/laya_router/seed0/`, `seed1/`, `seed2/` — all 3 trained seed checkpoints + `dev_eval.json`.

- **Remaining team tasks:**
  - **Pavan (`router.py` + app integration):** Create root `router.py` implementing `route(message, target_share=0.50)` per `Notes/interfaces.md` §2 (using `artifacts/laya_router/best`, `thresholds.json`, `config/router_question.json`, and `scripts/router_utils.truncate_message`), and wire it into `app/web_server.py`.
  - **WildChat sanity check:** Run the ~200-message WildChat real-chat pairwise check (`Claude` + `llama3.1:8b`) and hand-grade 50 answers.

*(Sections below document the earlier Phase 2 GSM8K TF-IDF prototype for reference.)*

---

## Navigate

- [What this project does](#what-this-project-does)
- [How the evaluated router works](#how-the-evaluated-router-works)
- [How to read the threshold](#what-does-the-threshold-mean)
- [Results](#held-out-results)
- [Run the live demo](#live-demo)
- [Replay demo](#replay-demo)
- [Reproduce the evaluation](#reproduce-the-evaluation)
- [Limitations and interpretation](#limitations-and-interpretation)
- [Project map](#project-map)

## What this project does

A router examines a question **before** an answer model runs. It chooses between a smaller, cheaper model and a larger, stronger model. The aim is to retain much of the strong model's answer quality while sending fewer questions to it.

This repository contains two separate things:

1. **The evaluated correctness router:** a TF-IDF plus logistic-regression classifier trained to predict whether the weak model will answer a GSM8K question correctly.
2. **The interactive live GUI:** RouteLLM 0.2.0's built-in, preference-trained BERT router chooses a local Qwen model, which then generates and displays an answer.

These are different routers, with different training signals. The GUI demonstrates RouteLLM's BERT route-and-answer path; it is **not** the classifier evaluated in the results below.

## At a glance

| Component | Setup |
|---|---|
| Weak model | Qwen2.5-1.5B-Instruct (`qwen2.5:1.5b` in Ollama) |
| Strong model | Qwen2.5-7B-Instruct (`qwen2.5:7b` in Ollama) |
| Evaluated data | 300 GSM8K training rows, 30 validation rows, 200 held-out test rows |
| Evaluated classifier | Word TF-IDF unigrams and bigrams (`min_df=2`) + logistic regression |
| Live GUI router | RouteLLM 0.2.0 built-in BERT router with its preference-trained checkpoint |
| Live answer generation | Selected local Qwen model via Ollama; no cloud API |
| Strong-call cost | A count proxy: each strong call costs 1 unit, each weak call 0; not measured dollars or latency |

## How the evaluated router works

The evaluated router learns from **correctness labels**. For each training question, both Qwen models answered; a shared parser extracted their answers and compared them with the GSM8K gold answer. The classifier sees only the question text and learns to predict whether the weak model will be correct.

```mermaid
flowchart LR
    Q[Question text] --> C[TF-IDF + logistic regression]
    C --> P[Predicted probability weak model is correct]
    P --> S[Strong-need score = 1 - predicted weak-correct probability]
    S --> T{Score >= validation threshold?}
    T -->|Yes| STRONG[Use strong model]
    T -->|No| WEAK[Use weak model]
    STRONG --> A[Score answer against GSM8K gold]
    WEAK --> A
```

### Training and evaluation flow

```mermaid
flowchart TD
    D[300 training questions] --> SPLIT[Seeded split by question]
    SPLIT --> FIT[270 fit rows: train TF-IDF and logistic regression]
    SPLIT --> VAL[30 validation rows: choose thresholds only]
    FIT --> FROZEN[Frozen classifier and parser]
    VAL --> FROZEN
    TEST[200 held-out test rows] --> EVAL[One frozen evaluation]
    FROZEN --> EVAL
    EVAL --> METRICS[Accuracy and strong-call share]
```

The held-out test set was reserved until the router and thresholds were fixed. It was evaluated once. Test rows did not train the classifier or select thresholds.

### Concepts in plain language

- **Weak and strong models:** The weak model is smaller and usually cheaper to run. The strong model is larger and generally more capable. “Weak” and “strong” describe their roles in this model pair, not a guarantee about every answer.
- **Correctness label:** `weak_correct` records whether the weak model's parsed answer matches the GSM8K gold answer. It is a task-specific label, not a human preference vote.
- **Router score:** The evaluated classifier estimates the weak model's chance of being correct. The code reverses that value into a *strong-need score*, so higher scores route to strong.
- **Threshold:** A cutoff for routing. If the strong-need score is at least the cutoff, the evaluated classifier selects the strong model. Thresholds were selected on validation data, not the test set.
- **Strong-call share:** The percentage of questions sent to the strong model. It is used as a cost proxy because real API prices and latency were not measured.
- **Random baseline:** Sends a target-like share of questions to strong without using question content. Reported values average three random seeds.
- **Oracle:** An upper bound that knows which model would be correct on each test question. It cannot be used at inference because it uses the answers' correctness labels.

### Validation calibration

The classifier was fit on 270 questions; 30 questions were used for validation and threshold calibration. Validation AUROC was **0.4943** and validation accuracy was **73.3% (22/30)**, tied with the always-weak majority baseline. The thresholds below target approximate strong-call shares; they do not guarantee the same share on new data.

| Intended strong-call share | Validation threshold | Validation strong calls |
|---:|---:|---:|
| 25% | 0.27866636 | 8 / 30 (26.7%) |
| 50% | 0.24489202 | 15 / 30 (50.0%) |
| 75% | 0.22884181 | 22 / 30 (73.3%) |

## What does the threshold mean?

A threshold is a **decision cutoff**, not a promise that an answer has a matching probability of being correct. For the evaluated correctness router, lowering the threshold sends more questions to the strong model; raising it sends fewer.

The live GUI has its own threshold control. That control compares RouteLLM BERT's preference-based routing score against the selected cutoff. At the default **0.50**, a score at least 0.50 selects the strong destination; a lower score selects the weak destination. This is separate from the validation thresholds above, and 0.50 is not calibrated to a target-call share.

## Held-out results

The frozen evaluated router and baselines were run on the same 200 GSM8K test questions. Accuracy is exact-match accuracy after parsing. “Share gap” is learned share minus random-mean share. The preregistered rule calls strong-call shares comparable when they differ by no more than 5 percentage points.

| Target share | Learned share | Learned accuracy | Random mean share | Random mean accuracy | Accuracy difference | Share gap | Comparable share? |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 25% | 39.5% | 83.0% | 23.0% | 76.3% | +6.67 pp | +16.50 pp | No |
| 50% | 60.0% | 87.0% | 47.5% | 81.3% | +5.67 pp | +12.50 pp | No |
| 75% | 70.0% | 87.5% | 72.3% | 86.2% | +1.33 pp | −2.33 pp | Yes |

At the 25% and 50% targets, the learned router used substantially more strong calls than the random baseline, so those are not like-for-like cost comparisons. At the 75% target, realized shares were within the 5-point rule and the learned router scored **1.33 percentage points higher** than the random mean.

| Test baseline | Strong-call share | Accuracy |
|---|---:|---:|
| Always weak | 0.0% | 72.0% |
| Always strong | 100.0% | 92.5% |
| Oracle upper bound | 23.5% | 95.5% |

The oracle is informational only and cannot be implemented as a router. The primary evaluation artifacts are local under the Git-ignored `results/` directory; see [Evaluation notes](notes/phase4_checks.md) and [the detailed progress report](docs/progress_phase_2.md).

## Live demo

The live page accepts a question, routes it with RouteLLM's BERT router, runs the selected local model, and displays the answer. It is served by your computer at `http://127.0.0.1:8000`; it is not a public hosted website.

### Requirements

- macOS/Linux terminal with Python environment containing RouteLLM 0.2.0 and its dependencies. In this project setup, it is at `~/routellm-clone/.venv/` outside this repo.
- Ollama running locally, with `qwen2.5:1.5b` and `qwen2.5:7b` available.
- RouteLLM's `routellm/bert_gpt4_augmented` checkpoint cached locally. It is a separate, preference-trained checkpoint; the live GUI does not use the correctness classifier.

### Start the live app

If Ollama is not already running, start it in a separate terminal:

```bash
ollama serve
```

In another terminal, from the repository directory:

```bash
cd ~/EL-3
HF_HOME=/private/tmp/routellm-hf-cache ~/routellm-clone/.venv/bin/python src/router_gui.py
```

Keep that terminal open and visit [http://127.0.0.1:8000](http://127.0.0.1:8000). If port 8000 is already occupied, the app may already be running; use that existing page instead of launching a second copy.

For a new machine, install/download the required Ollama models and BERT checkpoint first. Model/checkpoint downloads can be large. The GUI normally expects the BERT checkpoint to be cached; see `python src/router_gui.py --help` for supported startup options. Questions and answers are not saved by this app.

## Replay demo

The Streamlit page at `http://127.0.0.1:8501` replays saved outputs for the 200 pilot test items. It shows saved routes and answers; it does **not** run models or accept arbitrary new questions.

```bash
cd ~/EL-3
.venv-demo/bin/streamlit run app/demo.py --server.headless true --server.port 8501
```

The replay requires `.venv-demo/`, `results/cost_quality.csv`, `results/demo_predictions.json`, and the pilot model outputs under `data/`. Those data and result files are Git-ignored and are not included in a fresh clone. To use the replay elsewhere, first provide the corresponding local artifacts; it cannot regenerate them by itself.

## Reproduce the evaluation

The evaluation code and protocol are in the repository:

- `src/router_correctness.py` — classifier training, validation checks, and thresholds.
- `src/evaluate_routers.py` — frozen router, random baseline, and saved evaluation outputs.
- `src/evaluation_metrics.py` — shared metric calculations.
- `notes/prereg_2_7.md` — evaluation plan and comparison rule.
- `notes/phase4_checks.md` — held-out checks and manual recomputation.

The dataset labels, generated answers, and aggregate result files are local and Git-ignored. The repository alone does not contain enough data to re-run the held-out evaluation from scratch.

## Limitations and interpretation

- This is a small pilot: 300 training, 30 validation, and 200 test questions, from one evaluated dataset family and one model pair.
- Validation discrimination was weak: AUROC 0.4943, with accuracy tied to the always-weak baseline.
- The classifier depends on parsed model outputs. Formatting, incomplete generations, reasoning errors, and ambiguous gold answers can affect labels.
- Strong-call share is a call-count proxy. No dollar cost, throughput, or latency comparison was measured.
- The live GUI uses RouteLLM's preference-trained BERT router and local Qwen models. Its behavior is not measured by the correctness-router evaluation.
- The project is a prototype inspired by RouteLLM, not an independent implementation of its preference training and not a reproduction of its published results.

## Project map

| Path | Description |
|---|---|
| `src/answer_parsers.py` | GSM8K numeric and ARC multiple-choice answer parsing |
| `src/load_datasets.py` | GSM8K and ARC-Challenge loading |
| `scripts/generate_labels.py` | Generate model answers and correctness labels |
| `notebooks/generate_labels_colab.ipynb` | Colab labeling workflow |
| `src/router_correctness.py` | Evaluated correctness-based classifier and validation calibration |
| `src/evaluate_routers.py` | Frozen held-out evaluation and replay materialization |
| `src/router_gui.py`, `gui/index.html` | Live RouteLLM BERT route-and-answer GUI |
| `app/demo.py` | Streamlit replay of saved pilot answers |
| `notes/` | Protocol, run notes, validation, demo, and presentation sources |
| `docs/document.md` | Detailed project and evaluation write-up |
| `docs/progress_phase_2.md` | Current progress report and remaining work |
| `presentation/RouteLLM_Style_Router_Prototype.pptx` | Eight-slide project presentation |

## Credits

- **RouteLLM:** [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM), version 0.2.0. The project uses its routing framework, and the live GUI uses its built-in BERT router.
- **Datasets:** [GSM8K](https://github.com/openai/grade-school-math) and [AI2 ARC](https://allenai.org/data/arc).
- **Weak/strong answer models:** Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, served locally through [Ollama](https://ollama.com/).

---

<div align="center">

[![Back to top](https://img.shields.io/badge/Back%20to%20top-%E2%86%91-20334f?style=for-the-badge)](#)

</div>
