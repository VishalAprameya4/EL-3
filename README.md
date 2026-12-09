<div align="center">

# EL-3 · Laya Router

**A privacy-aware, locally hosted chat assistant that routes each message to a small or a large local model.**

[![Quick start](https://img.shields.io/badge/Quick%20start-Run%20the%20app-167d78?style=for-the-badge)](#run-the-app)
[![Architecture](https://img.shields.io/badge/Architecture-How%20it%20works-20334f?style=for-the-badge)](#current-architecture)
[![Results](https://img.shields.io/badge/Results-Held--out%20test-d88b4c?style=for-the-badge)](#phase-3-results)
[![History](https://img.shields.io/badge/History-RouteLLM--era%20prototype-50749a?style=for-the-badge)](#history-the-routellm-era-prototype)

**Project:** EL-3 · **Router:** Laya `0.5.6` · **Models:** Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct via Ollama

</div>

> **Credits.** The current router is built on [Laya](https://github.com/NandhaKishorM/laya) (`0.5.6`). The project began as a RouteLLM-inspired prototype built on [RouteLLM](https://github.com/lm-sys/RouteLLM) from lm-sys (version 0.2.0). That work is kept as history below. The current architecture does not use RouteLLM, and no result here is a reproduction of RouteLLM's published results.

---

## Status

- **Current architecture:** Laya router + local Qwen models via Ollama + a localhost web app. Implemented in this repository.
- **Phase 3 training and held-out test evaluation:** reported complete on branch `phase3` (see [Phase 3 results](#phase-3-results)). The trained checkpoint and calibration files are git-ignored and are not in this checkout.
- **End-to-end run:** the app and `router.py` are in the repository, but they have not been run end-to-end here because `artifacts/laya_router/` is absent. Treat the live app as unverified until it has been run with those files present.
- **Presentation and demo video:** not in this repository.

## What it does

Every chat message goes through the Laya router first, which chooses:

- **weak**: Qwen2.5-1.5B-Instruct answers (cheaper, faster), or
- **strong**: Qwen2.5-7B-Instruct answers (generally better, slower).

The goal is to keep most of the 7B model's quality while calling it less often. A slider sets the target share of messages sent to the strong model (10%, 25%, 50%, 75%, or 90%).

Scope for v1: English only, single-message routing (no chat history sent to the router), and general plus finance questions. Documents and file uploads are not supported.

## Current architecture

```mermaid
flowchart LR
    U[Browser at 127.0.0.1:8502] -->|POST /api/chat| S[app/web_server.py]
    S --> R[router.py: route]
    R --> L[Laya checkpoint, local CPU]
    L -->|score vs. dev threshold| D{strong?}
    D -->|no| W[Ollama: qwen2.5:1.5b]
    D -->|yes| G[Ollama: qwen2.5:7b]
    W -->|NDJSON stream| U
    G -->|NDJSON stream| U
```

Routing rules, in order (`router.py`):

| Case | Result | Reason tag |
|---|---|---|
| Empty message | No model is called | `empty` |
| Mostly non-Latin script (a simple check; Spanish and French are not caught) | Fixed "English only" reply; no model is called | `non_english` |
| Laya score ≥ threshold for the chosen target share | Strong model | `router` |
| Laya score below threshold | Weak model | `router` |
| Message truncated to fit Laya's input | Same decision as above | `too_long` |
| Decision took more than 2 s, or Laya raised an error | Strong model | `fallback` |
| Retry button on a weak reply | Strong model | `retry` |

Routing uses the same question text, option order, and head-plus-tail truncation as training (`config/router_question.json`, `scripts/router_utils.py`). Thresholds come from the dev split only.

## Phase 3 results

These numbers are reported in the team's handover notes. The checkpoint, thresholds, and `test_evaluation.json` are git-ignored artifacts and are not reproducible from this checkout alone.

**Held-out test set: 900 items (`scripts/evaluate_test.py`)**

| Target share | Always weak | Random (expected) | Laya (`seed0`) | TF-IDF + LR | Oracle | Laya realized share | Share error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% | 29.56% | 37.36% | **42.33%** (+4.97 pp vs random) | 44.11% | 65.78% | 24.33% | 0.67 pp |
| 50% | 29.56% | 45.17% | **49.00%** (+3.83 pp vs random) | 51.22% | 65.78% | 46.67% | 3.33 pp |
| 75% | 29.56% | 52.97% | **54.33%** (+1.36 pp vs random) | 55.89% | 65.78% | 71.00% | 4.00 pp |

- **AUROC (`strong_needed`):** Laya 0.6296; TF-IDF + LR 0.6665; always-strong 60.78% accuracy.
- **Pass mark (a), decisions: fail.** Laya beats random at 25% and 50%, but trails TF-IDF + LR by 1.56–2.22 pp across targets.
- **Pass mark (b), calibration: pass.** Realized strong shares are within ±5 pp of target (0.67–4.00 pp).
- **Pass mark (c), overhead: pass on GPU.** Laya median 19.32 ms vs `qwen2.5:1.5b` median 360.0 ms (5.37%, under the 10% limit). The team's CPU latency is about 132–182 ms (`Notes/run_log.md`). This is not a full end-to-end app latency.
- **By group at the 50% target:** facts 22.8% strong (30.4% accuracy), maths 71.4% (67.0%), knowledge 41.6% (40.3%), finance 50.9% (58.4%).

**Dev calibration (904 items, raw logits, temperature T = 5.0)**

| Seed | Mean routed acc @25/50/75% | Realized strong share | AUROC | ECE before → after | Flip rate @50% |
|---|---:|---|---:|---|---:|
| **`seed0` (selected)** | **51.18%** | 25.0% / 49.9% / 75.1% | 0.6643 | 0.3261 → 0.2702 | 12.28% |
| `seed1` | 50.92% | 25.0% / 50.0% / 74.9% | 0.6487 | 0.3300 → 0.2498 | 9.62% |
| `seed2` | 51.03% | 25.0% / 50.0% / 75.4% | 0.6522 | 0.3194 → 0.2281 | 7.85% |

Dev thresholds from `seed0`: 0.10 → 0.991988; 0.25 → 0.802509; 0.50 → 0.052775; 0.75 → 0.030398; 0.90 → 0.015906.

**Interpretation.** The router meets the calibration and overhead marks but does not beat the TF-IDF baseline. The result is a weak-to-moderate signal (AUROC 0.63–0.66), not a validated win. Dev thresholds are very different from one another, so they only mean something for the calibrated share they were fitted to.

## Privacy

What the code does (verified by reading the source; not yet by a network-isolated run):

- **Local only.** The server binds to `127.0.0.1`. Both GET and POST check the `Host` header; POST also checks `Origin`. Ollama is called at `127.0.0.1:11434` with environment proxies ignored (`app/ollama_client.py`).
- **No request logging.** `LayaHandler.log_message` is overridden to do nothing (`app/web_server.py`). The app writes no files and has no `print` or `logging` calls on the request path.
- **No browser storage.** Chat turns live only in React state and are gone when the tab closes. The frontend makes no `localStorage`, `sessionStorage`, or cookie calls.
- **No server-side history.** Each request carries only the latest message.
- **Strict browser policy.** Response headers set `Content-Security-Policy: default-src 'self'` (with `img-src 'self' data:`), so model output cannot load external images or scripts. Markdown images render as alt text and links render as plain text.
- **No external calls at runtime.** The frontend loads only its own assets. Laya loads its encoder from the local checkpoint when `encoder/` is present.

Not yet done:

- Hugging Face offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) is not set in the app, so a stray download is not blocked. The training and prep scripts do download from the Hub.
- A network-isolated run (for example `unshare -rn`) with the checkpoint present has not been done.
- Ollama's own bind address (`OLLAMA_HOST`) and debug logging are outside this repository. Confirm both before relying on the privacy claims.

## Run the app

Requirements:

- Python with the packages in `requirements.txt` (the README in that file explains the CUDA torch build). Use a repo-local virtualenv (`.venv/` is git-ignored).
- Node.js (for building the frontend).
- Ollama, with `qwen2.5:1.5b` and `qwen2.5:7b` pulled (`ollama pull qwen2.5:1.5b`, `ollama pull qwen2.5:7b`).
- The Laya checkpoint folder `artifacts/laya_router/` (git-ignored). It must contain `best/`, `calibration.json`, and `thresholds.json`. It is handed over separately and is not in the repository.

Steps, from the repository root:

```bash
# 1. Build the frontend once (creates web/dist/)
cd web && npm ci && npm run build && cd ..

# 2. Start Ollama in its own terminal if it is not already running
ollama serve

# 3. Start the app (module form is required; `python app/web_server.py` fails on imports)
.venv/bin/python -m app.web_server --port 8502
```

Open [http://127.0.0.1:8502](http://127.0.0.1:8502). If `artifacts/laya_router/` is missing, the app shows a setup message and does not substitute another model.

Optional settings: `ROUTER_DIR` (checkpoint folder, default `artifacts/laya_router`) and `ROUTER_DEVICE` (default `cpu`).

## Tests

Run each file directly (the test functions are pytest-style but use no pytest runner):

```bash
.venv/bin/python tests/test_router.py       # 12/12 pass (uses a fake scorer; no checkpoint needed)
.venv/bin/python tests/test_grading.py      # 41/41 pass
.venv/bin/python tests/test_truncation.py   # 4/4 pass
.venv/bin/python tests/test_evaluation.py   # 5/5 pass
```

These tests run without the Laya checkpoint. They do not test the trained model's output.

## Limitations

- **Weak routing signal.** AUROC is 0.63–0.66 on test. The router does not beat the TF-IDF baseline.
- **Small training data.** The Laya training set is 4,193 items from GSM8K, NQ-Open, TriviaQA, and other question sets. Real chat traffic has not been measured. A 200-message WildChat sanity check is planned but not run.
- **English only.** The non-English check catches only non-Latin scripts.
- **Single-message routing.** The router sees only the latest message, so follow-up questions may be routed poorly.
- **Latency and cost are not end-to-end measured.** The latency figures above cover only the Laya model; the cost proxy is a call count, not dollars.
- **Labels are noisy.** Labels depend on parsed model outputs, and gold answers can be ambiguous (see `Notes/02_data_and_labels.md`).

## Project map

| Path | What it is |
|---|---|
| `router.py` | `route(message, target_share)`: Laya scoring, thresholds, and routing rules |
| `app/web_server.py` | Localhost HTTP server: serves the built frontend and the `/api/chat` NDJSON stream |
| `app/ollama_client.py` | Streams replies from Ollama using the frozen settings |
| `app/routing.py` | Loads `router.py` and checks its output against the agreed interface |
| `web/` | React + Vite frontend (`src/Console.jsx`, `src/Answer.jsx`, styles) |
| `config/generation.json` | Frozen system prompt and Ollama options |
| `config/router_question.json` | The exact 2-option question Laya was trained with (`v1`) |
| `scripts/router_utils.py` | Shared head-plus-tail truncation and question builder |
| `scripts/train_router.py`, `scripts/prepare_laya_data.py` | Laya training and data preparation |
| `scripts/evaluate_test.py`, `scripts/evaluate_router.py` | Held-out evaluation and baselines |
| `scripts/generate_answers.py`, `scripts/grade_answers.py` | Answer generation and correctness grading |
| `scripts/build_pool.py`, `scripts/make_split.py`, `scripts/make_sample.py` | Question pool, splits, and sampling |
| `tests/` | Unit tests (see [Tests](#tests)) |
| `data/` | Labels, graded answers, and splits. Public benchmark questions and model outputs; no user chat data |
| `Notes/` | Team notes: design, data, evaluation, app, run log, and handover |

## History: the RouteLLM-era prototype

The project started as a RouteLLM-inspired study. This section records that phase. Its code and artifacts are not in this branch.

**What it was.** A router decided between Qwen2.5-1.5B and Qwen2.5-7B, scaled down from the RouteLLM framework (lm-sys, version 0.2.0).

- **Live GUI (RouteLLM 0.2.0).** RouteLLM's built-in BERT router, trained on human-preference labels from Chatbot Arena, chose the model, and a local Qwen model answered. The GUI used a separate RouteLLM checkpoint and did not use the correctness classifier below.
- **Correctness classifier (evaluated).** A TF-IDF plus logistic-regression classifier was trained on correctness labels from GSM8K (did the weak model get the question right?). It was fit on 270 training rows, calibrated on 30 validation rows, and evaluated once on 200 test rows.

**Phase 2 held-out results (GSM8K, 200 test items).**

| Target share | Learned share | Learned accuracy | Random mean share | Random mean accuracy | Accuracy difference | Share gap | Comparable share? |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 25% | 39.5% | 83.0% | 23.0% | 76.3% | +6.67 pp | +16.50 pp | No |
| 50% | 60.0% | 87.0% | 47.5% | 81.3% | +5.67 pp | +12.50 pp | No |
| 75% | 70.0% | 87.5% | 72.3% | 86.2% | +1.33 pp | −2.33 pp | Yes |

Always weak: 0% strong, 72.0% accuracy. Always strong: 100% strong, 92.5% accuracy. Validation AUROC was 0.4943, tied with the always-weak baseline. The preregistered rule calls shares comparable when they differ by no more than 5 percentage points.

**Why it moved on.** The Phase 2 classifier had weak validation discrimination, and the GUI depended on a preference-trained router that does not measure correctness on this task. Phase 3 replaces both with Laya, trained on the correctness labels of a larger question set. The Phase 2 replay demo (`app/demo.py`, Streamlit) and its results files are not in this repository. The Phase 2 presentation and progress report are also not in this repository.

## Limitations of the history

- The RouteLLM framework was used as a reference architecture; this work is a scaled-down reimplementation, not a reproduction of RouteLLM's published results.
- Phase 2 used one dataset family (GSM8K) and one model pair, with 300 training rows.

## Credits

- **Laya** (`0.5.6`): the router used in the current architecture.
- **RouteLLM** ([lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM), version 0.2.0): the framework for the RouteLLM-era prototype.
- **Datasets:** [GSM8K](https://github.com/openai/grade-school-math), [AI2 ARC](https://allenai.org/data/arc), NQ-Open, TriviaQA, MMLU-Pro, and the finance sets listed in `Notes/07_datasets_found.md`.
- **Models:** Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, served locally through [Ollama](https://ollama.com/).
