# Laya Correctness Router
## Dataset Study, Qwen Inference & Training Results — EL-3 Phase 2

> **Project objective:** Predict whether the small model Qwen2.5-1.5B is likely to answer a question correctly, so a routing system can use Qwen for suitable questions and reserve a larger model for questions where Qwen is less likely to succeed.
>
> **Current status:** Three Qwen inference pipelines completed; Laya fine-tuned in two experiments; validation and routing-threshold evaluation completed. End-to-end accuracy with the larger fallback model has **not** yet been measured.

---

## 1. The problem we are solving

A small language model is cheaper to run locally, but it does not answer every question correctly. A larger model can be used for difficult questions, but sending every question to it can increase latency and cost.

The Laya Correctness Router is designed to make a decision **before answer generation**:

> **Given a question, how likely is Qwen2.5-1.5B to answer it correctly?**

Laya predicts a probability of correctness. A threshold determines whether the question should go to Qwen or to the intended larger-model fallback.

### Overall system flow

```mermaid
flowchart TD
    U[Incoming question] --> L[Laya correctness router]
    L --> P[Predicted probability that Qwen is correct]
    P --> T{Probability >= threshold?}
    T -->|Yes| Q[Qwen2.5-1.5B local model]
    T -->|No| F[Larger model fallback]
    Q --> A[Answer returned]
    F --> A
```

Laya is **not** the answer-generating model. Qwen generates answers. Laya predicts whether Qwen is likely to get the question right.

---

## 2. Datasets used

We selected three benchmarks to cover different types of reasoning rather than training the router on mathematics alone.

| Dataset | Main domain | What its questions look like | Source | Official split counts used as context |
|---|---|---|---|---:|
| **GSM8K** | Grade-school mathematics | Word problems requiring arithmetic and multi-step reasoning, with worked solutions | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | 7,473 train; 1,319 test |
| **ARC-Challenge** | Science reasoning | Multiple-choice science questions with answer choices and a gold option | [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc), `ARC-Challenge` configuration | 1,119 train; 299 validation; 1,172 test |
| **MMLU-Pro** | Multidisciplinary knowledge and reasoning | Multiple-choice questions from subjects such as chemistry, law, biology, business, history and economics | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | 12,032 test; 70 validation; no conventional train split in the version used |

### MMLU-Pro subject composition in the selected 7,000 questions

| Subject | Questions |
|---|---:|
| Chemistry | 1,132 |
| Law | 1,101 |
| Other | 924 |
| Health | 818 |
| Psychology | 798 |
| Business | 789 |
| Biology | 717 |
| History | 381 |
| Economics | 340 |
| **Total** | **7,000** |

### Important MMLU-Pro provenance note

MMLU-Pro did not expose a conventional training split in the version used for this project. We selected the first **7,000** records from its 12,032-question official test split for router supervision. The remaining **5,032** records are a **custom disjoint held-out subset**. They must not be described as an untouched official MMLU-Pro test benchmark.

---

## 3. Qwen inference and correctness labelling

We ran **Qwen2.5-1.5B** locally through Ollama on the selected questions. This was inference, not Qwen training: Qwen generated an answer for each question, and we saved its raw response.

The generated answer was then compared with the dataset's gold answer.

### How a raw answer becomes a label

```mermaid
flowchart TD
    X[Dataset question and gold answer] --> Q[Qwen2.5-1.5B generates a response]
    Q --> R[Save raw response]
    R --> E[Extract final number or multiple-choice option]
    E --> C{Can the answer be evaluated?}
    C -->|Yes, matches gold| Y1[Label 1: correct]
    C -->|Yes, does not match| Y0[Label 0: incorrect]
    C -->|No reliable extraction or generation failure| YN[Label null: ungradable]
    Y1 --> D[Supervision data for Laya]
    Y0 --> D
    YN --> H[Keep for audit; exclude from binary training]
```

The labels mean:

- **`1` — Correct:** Qwen's extracted answer matches the gold answer.
- **`0` — Incorrect:** A valid answer was extracted, but it does not match the gold answer.
- **`null` — Ungradable:** Generation or answer extraction did not produce a reliable result. A `null` is not automatically a wrong answer, so it is excluded from binary supervised training.

For GSM8K, the pipeline extracts the final numerical answer and compares normalized numeric values. For ARC-Challenge and MMLU-Pro, it extracts the selected option and compares it with the canonical gold choice.

### Qwen inference results

| Dataset | Total records | Correct (`1`) | Incorrect (`0`) | Null | Accuracy on valid parses | Strict accuracy (null counted as not correct) |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 7,473 | 5,464 | 2,004 | 5 | 73.17% | 73.12% |
| ARC-Challenge | 1,119 | 790 | 303 | 26 | 72.28% | 70.60% |
| MMLU-Pro selected 7K | 7,000 | 1,962 | 4,292 | 746 | 31.37% | 28.03% |
| **Combined** | **15,592** | **8,216** | **6,599** | **777** | — | — |

*Accuracy on valid parses excludes `null` records from the denominator. Strict accuracy uses all records, so ungradable responses do not count as correct.*

### Combined supervision pool

| Measure | Count |
|---|---:|
| Total evaluated records | 15,592 |
| Correct labels (`1`) | 8,216 |
| Incorrect labels (`0`) | 6,599 |
| Ungradable labels (`null`) | 777 |
| **Usable binary-labelled examples** | **14,815** |

The binary pool contains **55.46% positive labels** (`1`) and **44.54% negative labels** (`0`).

---

## 4. Training and validation split

We split the 14,815 usable examples into training and validation partitions using **90/10 grouping with random seed 42**. Identical and normalized duplicate questions were kept in the same partition to reduce train-validation leakage.

| Partition | Total | Correct label (`1`) | Incorrect label (`0`) | Positive ratio |
|---|---:|---:|---:|---:|
| **Training** | 13,334 | 7,386 | 5,948 | 55.39% |
| **Validation** | 1,481 | 830 | 651 | 56.04% |
| **Total** | **14,815** | **8,216** | **6,599** | **55.46%** |

- Normalized question groups: **14,481**.
- Question groups shared across train and validation: **0**, according to the split audit.
- The validation set was not used for gradient updates. It was used to measure model performance and evaluate thresholds.

The validation majority-class baseline is **56.04%**: a trivial classifier that predicts `1` for every validation question would achieve this accuracy.

---

## 5. What Laya is and how it was adapted

We started from the published [Laya model](https://huggingface.co/convaiinnovations/laya), rather than creating a language model from scratch. The English Laya checkpoint uses a **ModernBERT-large** encoder backbone and a specialised decision head.

For this task, Laya was configured with a native Boolean decision (`noul`) whose meaning is:

> “Would Qwen2.5-1.5B likely answer this question correctly?”

- Target `true` corresponds to correctness label `1`.
- Target `false` corresponds to correctness label `0`.
- The input contains the original question and, for multiple-choice datasets, the answer choices.
- The input **does not** contain Qwen's generated response, gold answer, predicted answer, correctness label or evaluation metadata. Those fields are used to create the target label, not as information available to the router before generation.

### Model and training setup

| Component | Configuration |
|---|---|
| Laya backbone | ModernBERT-large, 28 transformer layers, hidden dimension 1,024 |
| Total model size | Approximately 420–421 million parameters |
| Decision interface | Typed Boolean decision (`noul`) |
| Training objective | Laya's supported soft cross-entropy (`soft-ce`) fine-tuning path |
| Hardware | NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MB reported VRAM |
| Training split | 13,334 examples |
| Validation split | 1,481 examples |
| Epochs | 1 per experiment |

### Two fine-tuning experiments

**Experiment 1 — Frozen encoder (head-only fine-tuning)**

- The full ModernBERT encoder was frozen: its pretrained weights were not updated.
- Only the task-specific decision head was trained.
- Head learning rate: `1e-4`.
- Training duration: approximately **460.6 seconds (7.68 minutes)**.
- Checkpoint: `artifacts/laya_correctness_router/checkpoint/`.

**Experiment 2 — Final two encoder layers unfrozen**

- The lower encoder layers remained frozen.
- The final two transformer layers (`layers.26` and `layers.27`), `final_norm`, and the decision head were trainable.
- Trainable parameters: approximately **49.7 million**.
- Encoder learning rate: `1e-5`.
- Decision-head learning rate: `1e-4`.
- Used mixed-precision FP16 and gradient checkpointing to manage GPU memory.
- Training duration: approximately **776.4 seconds (12.94 minutes)**; reported peak VRAM usage was **3,676 MB**.
- Checkpoint: `artifacts/laya_correctness_router/checkpoint_unfrozen_final2/`.

**What “frozen” means:** the component still processes the input, but its weights remain unchanged during training. **Unfreezing** allows the selected weights to update. Experiment 2 therefore allowed the top of the encoder to adapt to the correctness-prediction task while preserving the lower pretrained layers.

This was a task-specific supervised fine-tuning of Laya. It was **not** a reproduction of the original Laya RLCD training procedure.

---

## 6. Laya validation results

The following metrics were measured on the same **1,481 held-out validation examples**. Classification accuracy uses the default decision boundary of probability `0.50`.

### Experiment comparison

| Metric | Majority baseline | Experiment 1: frozen encoder | Experiment 2: final two layers unfrozen | Better result |
|---|---:|---:|---:|---|
| **Validation accuracy** | 56.04% | 59.55% | **61.72%** | Exp 2 |
| **Macro-F1** | 0.3592 | 0.5440 | **0.5759** | Exp 2 |
| **Binary-F1 (label 1)** | 0.7183 | 0.6973 | **0.7082** | Exp 2 vs Exp 1; baseline is higher |
| **Precision (label 1)** | 0.5604 | 0.6005 | **0.6181** | Exp 2 |
| **Recall (label 1)** | 1.0000 | 0.8313 | 0.8289 | Exp 1 |
| **AUROC** | 0.5000 | 0.5991 | **0.6356** | Exp 2 |
| **Brier score** *(lower is better)* | 0.2463 | 0.2393 | **0.2335** | Exp 2 |
| **Expected Calibration Error (ECE)** *(lower is better)* | 0.4396 | **0.0224** | 0.0331 | Exp 1 |

**Main result:** Experiment 2 improved validation classification accuracy from **59.55% to 61.72%** (+2.17 percentage points) and AUROC from **0.5991 to 0.6356** (+0.0365) compared with Experiment 1. Its Brier score also improved. ECE was slightly worse than Experiment 1, so not every metric improved.

### What the metrics mean

- **Accuracy:** Fraction of validation examples for which Laya predicted the correct binary label.
- **Precision:** Of the examples Laya predicted as likely correct, the fraction whose Qwen label was actually `1`.
- **Recall:** Of the examples whose Qwen label was `1`, the fraction Laya identified as likely correct.
- **Macro-F1:** Average of the F1 scores for the two classes, giving both classes equal weight.
- **AUROC:** How well Laya ranks actually correct Qwen cases above incorrect ones across possible thresholds. `0.5` is random-like ranking; `1.0` is perfect ranking.
- **Brier score:** Measures squared error between predicted probabilities and binary outcomes; lower is better.
- **ECE:** Summarises the difference between predicted confidence and observed correctness across probability bins; lower is better.

### Per-dataset validation classification results — Experiment 2

| Dataset | Validation examples | Qwen correctness baseline | Laya classification accuracy | Macro-F1 | AUROC | Brier score |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 766 | 73.50% (563/766) | 71.93% (551/766) | 0.4634 | 0.4821 | 0.2135 |
| ARC-Challenge | 94 | 75.53% (71/94) | 60.64% (57/94) | 0.5139 | 0.5328 | 0.2368 |
| MMLU-Pro | 621 | 31.56% (196/621) | 49.28% (306/621) | 0.4769 | 0.5065 | 0.2575 |
| **Overall** | **1,481** | **56.04% (830/1,481)** | **61.72% (914/1,481)** | **0.5759** | **0.6356** | **0.2335** |

The per-dataset results show that performance is not uniform. MMLU-Pro classification accuracy improved substantially over its own Qwen baseline, while GSM8K and ARC-Challenge classification accuracy remained below their respective Qwen correctness baselines. The validation sample for ARC is also relatively small (`N=94`), so that estimate is less stable.

---

## 7. Routing threshold evaluation

Laya outputs a probability that Qwen will answer correctly. A routing threshold, written as `τ` (tau), controls how selective the small-model route is:

\[
\text{Route to Qwen if } P(\text{Qwen correct} \mid x) \geq \tau
\]

If the probability is below the threshold, the intended architecture sends the question to the larger fallback model.

### Experiment 2 threshold sweep

| Threshold (`τ`) | Routed to Qwen | Small-route coverage | Fallback rate | Accepted Qwen accuracy | Correct / routed |
|---:|---:|---:|---:|---:|---:|
| 0.45 | 1,281 | 86.50% | 13.50% | 59.72% | 765 / 1,281 |
| 0.50 | 1,113 | 75.15% | 24.85% | 61.81% | 688 / 1,113 |
| 0.52 | 1,024 | 69.14% | 30.86% | 62.01% | 635 / 1,024 |
| **0.54** | **949** | **64.08%** | **35.92%** | **63.12%** | **599 / 949** |
| 0.56 | 833 | 56.25% | 43.75% | 65.07% | 542 / 833 |
| 0.58 | 714 | 48.21% | 51.79% | 65.55% | 468 / 714 |
| 0.60 | 600 | 40.51% | 59.49% | 67.17% | 403 / 600 |

### Per-dataset routing counts

| Threshold | Measure | GSM8K (`N=766`) | ARC (`N=94`) | MMLU-Pro (`N=621`) | Total (`N=1,481`) |
|---:|---|---:|---:|---:|---:|
| **0.50** | Routed to Qwen | 732 | 64 | 317 | **1,113** |
| | Correct among routed | 540 | 49 | 99 | **688** |
| | Accepted accuracy | 73.77% | 76.56% | 31.23% | **61.81%** |
| **0.54** | Routed to Qwen | 684 | 39 | 226 | **949** |
| | Correct among routed | 499 | 31 | 69 | **599** |
| | Accepted accuracy | 72.95% | 79.49% | 30.53% | **63.12%** |
| **0.56** | Routed to Qwen | 640 | 28 | 165 | **833** |
| | Correct among routed | 466 | 22 | 54 | **542** |
| | Accepted accuracy | 72.81% | 78.57% | 32.73% | **65.07%** |
| **0.60** | Routed to Qwen | 515 | 10 | 75 | **600** |
| | Correct among routed | 372 | 8 | 23 | **403** |
| | Accepted accuracy | 72.23% | 80.00% | 30.67% | **67.17%** |

Every per-dataset routed count and accepted-correct count sums to the aggregate total in the corresponding row.

### Interpreting the trade-off

- At **`τ = 0.54`**, Laya selects Qwen for 64.08% of validation queries. Qwen is correct on 63.12% of that selected subset.
- At **`τ = 0.56`**, Laya selects Qwen for 56.25% of validation queries, and the selected subset's Qwen accuracy rises to 65.07%.
- Raising the threshold generally sends fewer questions to Qwen and increases accepted-route accuracy. It also increases the number sent to fallback.

These are validation-set selection results, not a measurement of the accuracy of the complete two-model cascade. The larger fallback model's answers have not been evaluated on the fallback subset, so full cascade accuracy is **not available**.

---

## 8. What the results establish — and what they do not

### Established by this work

- Qwen2.5-1.5B inference and correctness labelling were completed for the selected records from all three datasets.
- A combined pool of 14,815 binary-labelled examples was created after excluding 777 ungradable records.
- Laya was fine-tuned in two configurations and evaluated on a separate 1,481-example validation partition.
- Experiment 2 performed better than Experiment 1 on validation accuracy, macro-F1, AUROC and Brier score.
- The saved Experiment 2 checkpoint was loaded in a fresh process and produced valid Boolean/probability predictions.
- A validation threshold sweep quantified the trade-off between Qwen route coverage and accepted Qwen accuracy.

### Limitations to state clearly

1. **Moderate discrimination:** Experiment 2 AUROC is 0.6356. This is better than Experiment 1, but not strong enough to claim highly reliable prediction for every question.
2. **Domain variation:** GSM8K, ARC-Challenge and MMLU-Pro results differ. The model should not be described as equally reliable across all domains.
3. **No measured cascade accuracy:** The larger fallback model has not been run and evaluated on the fallback subset for this report.
4. **MMLU-Pro provenance:** The selected 7,000 training records came from the official test split. The remaining 5,032 are a custom held-out subset, not an untouched official benchmark.
5. **Validation is not a final independent test:** The reported router metrics are validation results. Further independent evaluation is required before production claims.

---

## 9. Artifacts and reproducibility

The local project keeps the model and evaluation artifacts under:

`artifacts/laya_correctness_router/`

| Artifact | Purpose |
|---|---|
| `checkpoint/` | Experiment 1: frozen-encoder checkpoint |
| `checkpoint_unfrozen_final2/` | Experiment 2: selected final-two-layers-unfrozen checkpoint |
| `split_manifest.json` | Reproducible train/validation partition record |
| `train.log` | Experiment 1 training log |
| `train_exp2.log` | Experiment 2 training log |
| `validation_metrics.json` | Experiment 1 validation metrics |
| `validation_metrics_exp2.json` | Experiment 2 validation metrics |
| `val_predictions.jsonl` | Experiment 1 validation predictions |
| `val_predictions_exp2.jsonl` | Experiment 2 validation predictions |
| `inference_verification.json` | Fresh-process checkpoint inference verification |
| `routing_threshold_evaluation.json` | Experiment 1 routing threshold results |
| `routing_threshold_evaluation_exp2.json` | Experiment 2 routing threshold results |

Generated JSONL files, logs and model checkpoint weights are local artifacts and should remain excluded from Git unless there is an explicit decision to publish them through an appropriate artifact-storage mechanism.

---

## 10. Short project summary

The project uses Qwen2.5-1.5B to generate answers for mathematics, science and multidisciplinary reasoning questions. We compare those answers with benchmark gold answers and use the resulting correctness labels to fine-tune Laya as a pre-generation correctness predictor. Our best experiment selectively unfroze the final two ModernBERT encoder layers and achieved **61.72% validation classification accuracy**, **0.5759 macro-F1**, and **0.6356 AUROC**. A threshold sweep showed that at `τ = 0.54`, 64.08% of validation questions would be routed to Qwen, with 63.12% accuracy among that selected subset. The approach is a working correctness-routing research prototype; full cascade accuracy remains to be measured with the larger fallback model.
