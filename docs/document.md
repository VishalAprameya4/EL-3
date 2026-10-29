# RouteLLM-style correctness router prototype

This note summarizes the prototype and its held-out evaluation. RouteLLM (lm-sys, `routellm` 0.2.0) is credited as the framework inspiration; this work is a scaled-down reimplementation, not a reproduction of RouteLLM results.

## 1. Purpose

This is a scaled-down router prototype built with the RouteLLM architecture/framework from lm-sys (`routellm` 0.2.0). RouteLLM is credited as the source of the framework; this project is a reimplementation inspired by it, not a reproduction of RouteLLM's published results.

The prototype changes the label being learned. RouteLLM's learned routers use preference data; its BERT router is a sequence classifier. This prototype instead uses correctness labels: whether the weak model's answer matches the GSM8K gold answer. The implemented classifier uses the question text to predict whether the weak answer is likely to be correct. Dataset parsing and the correctness-label pipeline are project work. See the [lm-sys RouteLLM README](https://github.com/lm-sys/RouteLLM#routers) for the preference-data description; the installed `routellm` 0.2.0 BERT implementation is in `routellm/routers/routers.py`, lines 106–130.

## 2. What is done

- **Phase 0:** A random-router demonstration was run, and Phase 0 was merged into the team repository in PR #1. The two recorded runs show the random choice can differ for the same prompt.
- **Phase 1:** A code trace was written on branch `surya-phase1`. It has not been opened as a PR. The trace covers RouteLLM controller routing, the base router comparison, the random router, and threshold calibration. Its note is on that branch and is not present in the currently checked-out `surya-phase2` tree.
- **Phase 2, sections 2.1–2.5:**
  - GSM8K numeric parsing handles boxed answers, `####` answers, and a last-number fallback. ARC parsing normalizes letter and numeric choices. The parser test suite has 18 passing tests, as recorded in the project status notes.
  - The dataset loader covers GSM8K (`main`) and ARC-Challenge. The verified split sizes are GSM8K train 7,473/test 1,319 and ARC-Challenge train 1,119/validation 299/test 1,172.
  - A greedy GSM8K labeling script and a Colab notebook are prepared. The notebook uses Qwen2.5-1.5B-Instruct as the weak model and Qwen2.5-7B-Instruct as the strong model for the pilot.
  - The local pilot CSV combines weak/strong correctness labels and contains 300 training rows and 200 held-out rows. Its fields are `query`, `weak_correct`, `strong_correct`, and `split`. Training-only checks reported no dropped rows and unique `(item_id, split)` keys. Four corresponding model/split JSONL outputs are present locally; they are ignored by Git.

## 3. Validation checks (training rows only)

The classifier was fit on 270 of the 300 training rows; the remaining 30 training rows were used for validation. No test rows or labels were used for fitting, calibration, or these checks.

| Check | Result |
|---|---:|
| Validation AUROC for `weak_correct` | 0.4943 |
| Classifier validation accuracy | 0.7333 (22/30) |
| Majority baseline (always predict weak correct) | 0.7333 (22/30) |
| Classifier minus majority accuracy | 0.0000 |

AUROC is below 0.55 and indicates no useful discrimination on this small validation sample. The classifier was not changed to improve it. At the 50% validation threshold (`tau = 0.24489202`), the first validation row had `p_weak = 0.7891` and `s = 0.2109`; because `s < tau`, it was routed weak. The data file contains no `item_id` or `query_id`, so the row is identified by its deterministic validation position and query excerpt in `results/phase3_validation_checks.json`.

The strongest positive TF-IDF features include `as`, `their`, `pounds`, `price`, and `spent`; the strongest negative features include `he`, `his`, `for`, `week`, and `game`. Several are common words, so the feature pattern looks noisy rather than like a clear correctness signal. These are model associations, not causal explanations.

## 4. Training-split results only

The table reports correctness accuracy on the 300 training examples, broken down by the answer parser's output format. Accuracy is correct parsed predictions divided by parseable predictions in that format. These are training-split figures, not held-out evaluation.

| Model | Parser format | Correct / parseable | Training accuracy |
|---|---|---:|---:|
| Qwen2.5-1.5B-Instruct (weak) | boxed | 193 / 257 | 75.1% |
| Qwen2.5-1.5B-Instruct (weak) | fallback | 27 / 43 | 62.8% |
| Qwen2.5-1.5B-Instruct (weak) | hash | 0 / 0 | n/a — no rows |
| **Qwen2.5-1.5B-Instruct (weak)** | **all formats** | **220 / 300** | **73.3%** |
| Qwen2.5-7B-Instruct (strong) | boxed | 269 / 290 | 92.8% |
| Qwen2.5-7B-Instruct (strong) | fallback | 3 / 9 | 33.3% |
| Qwen2.5-7B-Instruct (strong) | hash | 0 / 1 | 0.0% |
| **Qwen2.5-7B-Instruct (strong)** | **all formats** | **272 / 300** | **90.7%** |

Among the same 300 training items, **55** were weak-wrong/strong-right. This is a training-split count only.

### Training-only answer review

- Across the training outputs, there are **16 weak-model** and **6 strong-model** fallback-format rows where the parsed answer is wrong against the dataset gold. Manual review classifies the 22 wrong fallback rows as **7 extraction/parser failures**, **7 incomplete generations**, and **8 wrong-reasoning answers**. These counts use training outputs only.
- There are **25 training rows** where both models' parsed predictions differ from the dataset gold answer.
- **Item 4718 is confirmed:** the question gives 3 writing hours per night at 5 pages per hour, so 735 pages take 49 nights, or 7 weeks. The gold answer 7 matches the question.
- **Item 6286 is ambiguous:** the dataset gold answer is 27,201, counting the queen as one additional bee; both model predictions are 27,200 and do not count the queen. The mismatch is recorded with this wording ambiguity.

## 5. Held-out test results

The preregistered evaluation ran once on the 200 test rows. The cost measure is a call-count proxy: one unit per strong call and zero per weak call. Random accuracy is the mean of seeds 0, 1, and 2. A comparison counts as similar in realized share only when it is within 5 percentage points of the random mean at the same target.

| Target strong share | Learned share | Learned accuracy | Random mean share | Random mean accuracy | Accuracy gap | Share gap | Similar? |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 25% | 39.5% | 83.0% | 23.0% | 76.3% | +6.67 pp | +16.50 pp | No |
| 50% | 60.0% | 87.0% | 47.5% | 81.3% | +5.67 pp | +12.50 pp | No |
| 75% | 70.0% | 87.5% | 72.3% | 86.2% | +1.33 pp | −2.33 pp | Yes |

The learned router beats random at a similar realized share only at the 75% target, by 1.33 percentage points. At 25% and 50%, its accuracy is higher but it sends substantially more queries to the strong model, so those points are not comparable at similar realized cost.

Always weak achieved 72.0% accuracy at a 0% strong-call share. Always strong achieved 92.5% at 100%. The oracle upper bound achieved 95.5% accuracy with 23.5% strong calls; it routes only weak-wrong/strong-right items up to the target count and is not an implementable router. CSV and JSON results match row by row; the plot shows the same data and random min-to-max band.

## 6. Known issues and caveats

- **Fallback-format generations:** The parser used the last number in 43 weak-model training outputs and 9 strong-model training outputs. Training accuracy for those rows was 27/43 (weak) and 3/9 (strong). This fallback is less constrained than an explicitly boxed final answer and merits review.
- **Correctness-label noise:** Labels depend on parsing the model output and comparing it with the dataset gold answer. Training review found extraction/parser failures, incomplete generations, and wrong-reasoning outputs; these remain in the data as recorded.
- **Item 6286 wording ambiguity:** The gold answer counts the queen in addition to the hive's 27,200 bees; both model outputs give 27,200 without that extra bee. The source answer is retained and the ambiguity is noted above.
- **Split-local IDs:** `item_id` is the original row index within a dataset split, not a globally unique ID. Five numeric IDs occur in both the train and held-out JSONL ID sets: 186, 331, 589, 893, and 1203. This identifier overlap alone does not show that the questions themselves are duplicated; use `(split, item_id)` when joining these records.
- The classifier is a simplified TF-IDF plus logistic-regression model, not RouteLLM's BERT router. It was evaluated on only 30 validation rows and 200 test rows from one pilot dataset and one weak/strong model pair. Results describe this setup only.
- Strong-call share is only a call-count cost proxy; measured cost and latency are not verified.
- Incomplete outputs and extraction failures remain limitations; test-side error categories are not verified.

## 7. Current status and work not done

- A deterministic 20-row training-only hand-check review is prepared at `notes/phase2_handcheck_review.md`; user review and any correction decision remain pending.
- Phase 2.6 training-only classifier, validation checks, and thresholds are complete. Validation AUROC is 0.4943; the result is weak and is not tuned.
- Phase 2.7 held-out evaluation and verification are complete. Results are reported above; do not change the router, thresholds, parser, or evaluator based on them.
- The eight-slide presentation is built at `presentation/RouteLLM_Style_Router_Prototype.pptx`; its source map is `notes/presentation_sources.md`. The user approved including the deck in the current push on 2026-10-30.
- Phase 2.8 code, results/notes, and documentation commits are on `surya-phase2`; no PR was opened. The result files and presentation deck remain uncommitted because they are ignored or lack recorded team approval.
- The local GUI in `gui/index.html` and `src/router_gui.py` uses RouteLLM 0.2.0's built-in BERT router through `Controller.route()`, then calls the selected local Qwen2.5 answer model via Ollama and displays its response. It uses RouteLLM's default preference-trained checkpoint and does not use or modify this project's correctness classifier. The user approved the checkpoint and answer-model downloads. The default GUI is at `http://127.0.0.1:8000`; questions and answers are not saved and no cloud API is used. A recorded backup demo is not done.
- The Streamlit replay app at `app/demo.py` is built and running at `http://127.0.0.1:8501`. It displays saved answer outputs for the 200 pilot questions and does not run models or accept arbitrary prompts. After explicit user approval, the frozen router was applied once more to the test prompts to materialize the routes needed for replay; no thresholds were tuned and aggregate evaluation files were not rewritten. All 14 supported summary rows match `results/cost_quality.csv`. See `notes/phase5_demo.md`.

## 8. How to reproduce the labeling setup

### Local RouteLLM environment

From the repository, activate the installed RouteLLM environment and check that Python is using it:

```bash
source ~/routellm-clone/.venv/bin/activate
python -c "import routellm, sys; print(sys.prefix)"
```

The expected prefix is under `~/routellm-clone/.venv`. The parser tests were run with this environment. The model-label generation itself requires CUDA and is intended for Colab, not this Mac.

### Colab labeling steps

Use the prepared Colab notebook. Its documented flow is to check GPU availability, install `transformers`, `accelerate`, and `datasets`, upload the parser and labeling script in the Colab Files panel, run the five-item smoke generation, and then generate 300 training examples and 200 held-out examples for each model. Generation is greedy, batched, and uses the `gsm8k-boxed-v1` prompt. The script records the original split row index as `item_id`.

Download the four generated JSONL files from Colab and place them in the repository's `data/` directory with these names:

- `data/weak_train.jsonl`
- `data/weak_test.jsonl`
- `data/strong_train.jsonl`
- `data/strong_test.jsonl`

The notebook outputs files in its current Colab working directory; download is explicit in the notebook. Locally, `data/` is Git-ignored, so the JSONL files and merged pilot CSV are not in Git. Do not treat the notebook's all-split summary cell as permission to tune against held-out results; evaluation is reserved for the designated held-out phase.

## 9. Team split and open decisions

- **Team task ownership:** not verified in the repository.
- **Scope agreement:** the repository describes a RouteLLM-style correctness prototype, but agreement by the team and supervisor on replacing the Laya-based direction is **not verified**.
- **Strong model:** the current pilot records use Qwen2.5-7B-Instruct, and the notebook runs the pilot in Colab. Whether this is the team's final approved strong-model choice is **not verified**.
- **Vishal's Laya track:** status and results are **unknown/not verified** here. Do not claim a comparison or outcome without results supplied in the agreed format.
- **Results in Git:** `data/` and `results/` are currently ignored by Git. Whether final result artifacts should be committed is still an open team decision.

## 10. File map

| Path | What it contains / status |
|---|---|
| `docs/document.md` | This teammate-facing status note. |
| `README.md` | Prototype status and explicit RouteLLM credit. |
| `CLAUDE.md` | Project instructions and verified-status ledger. |
| `AGENTS.md` | Matching project instructions for coding assistants. |
| `.gitignore` | Ignores local data, results, virtual environments, secrets, and generated Python files. |
| `src/phase0_random.py` | Phase 0 random-router demonstration. |
| `notes/phase0_routellm_basics.md` | Phase 0 observations and RouteLLM notes. |
| `notes/phase1_code_trace.md` | Phase 1 trace on `surya-phase1`; not present in the current checkout. |
| `src/answer_parsers.py` | GSM8K numeric and ARC multiple-choice answer parsers. |
| `src/router_correctness.py` | Training-only TF-IDF plus logistic-regression classifier and validation-only threshold calibration. |
| `src/evaluate_routers.py` | Frozen one-time test evaluation and output generation. |
| `src/router_gui.py` | Local GUI server backed by the installed RouteLLM 0.2.0 `Controller.route()` BERT path and Ollama answer models. |
| `gui/index.html` | RouteLLM BERT prompt, threshold, and destination interface. |
| `notes/phase5_gui.md` | Router choice, runtime requirements, and download status. |
| `notes/phase4_checks.md` | Test result comparisons and hand recomputation. |
| `notes/prereg_2_7.md` | Freeze commit, checksums, thresholds, and evaluation rules. |
| `notes/presentation_sources.md` | Slide-by-slide content source map and visual verification notes. |
| `notes/run_log.md` | Commands and key outputs for the evaluation run. |
| `results/cost_quality.csv` | Test routing outcomes; ignored by Git. |
| `results/test_summary.json` | Full test summary; ignored by Git. |
| `results/cost_quality.png` | Cost-quality plot; ignored by Git. |
| `tests/test_answer_parsers.py` | Parser tests; 18 passing tests are recorded in the project status. |
| `src/load_datasets.py` | Loads GSM8K and ARC-Challenge and prints split details. |
| `scripts/generate_labels.py` | Greedy, resumable GSM8K JSONL label-generation script. |
| `notebooks/generate_labels_colab.ipynb` | Colab workflow for smoke generation and pilot labels. |
| `notes/phase2_pipeline.md` | Prompt and label-generation pipeline notes. |
| `data/routing_pilot.csv` | Local merged pilot labels with query, weak/strong correctness, and split. Git-ignored. |
| `data/weak_train.jsonl` | Local weak-model training generations and parsed labels. Git-ignored. |
| `data/strong_train.jsonl` | Local strong-model training generations and parsed labels. Git-ignored. |
| `data/weak_test.jsonl` | Local weak-model held-out generations and parsed labels. Git-ignored; no held-out metric is reported here. |
| `data/strong_test.jsonl` | Local strong-model held-out generations and parsed labels. Git-ignored; no held-out metric is reported here. |
| `~/routellm-clone/.venv/` | Separate Python environment containing RouteLLM 0.2.0; not part of this repository. |
