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

> **Credit and scope.** This project is a scaled-down reimplementation inspired by the [RouteLLM framework from lm-sys](https://github.com/lm-sys/RouteLLM). RouteLLM supplies the routing framework and the live GUI's built-in BERT router. The evaluated classifier in this project is our correctness-based implementation. This is **not** a reproduction of RouteLLM's published results.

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
