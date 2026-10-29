# Progress Report: Phase 2 and Current Project Status

**As of:** 30 October 2026
**Project:** EL-3 RouteLLM-style correctness router prototype
**Repository branch:** `surya-phase2`

## Executive summary

The project has completed the GSM8K pilot pipeline, trained and calibrated a small correctness router, and run the preregistered 200-item held-out evaluation. The pilot uses 300 training questions and 200 test questions, with Qwen2.5-1.5B-Instruct as the weak model and Qwen2.5-7B-Instruct as the strong model.

The learned TF-IDF/logistic-regression router beat the random baseline at a comparable realized strong-call share only at the 75% target: 87.5% accuracy at a 70.0% strong-call share versus the random mean of 86.2% at 72.3%, a 1.33 percentage-point accuracy difference. The comparisons at 25% and 50% targets are not like-for-like because the learned router made substantially more strong calls than the random mean.

The repo also contains a separate interactive GUI that follows RouteLLM 0.2.0's built-in BERT routing path and then generates an answer with the selected local Qwen model through Ollama. A separate Streamlit app replays saved answers for the pilot test items; it does not run models. The eight-slide presentation and project code were pushed to `nerdskp/EL-3` in commit `18c5ec2`.

## Project framing

This is a scaled-down reimplementation inspired by the RouteLLM framework from lm-sys. RouteLLM is credited as the source of the framework. The evaluated prototype learns from correctness labels—whether the weak model's parsed answer matches the GSM8K gold answer—rather than RouteLLM's human-preference labels. The correctness classifier is project work; it is **not** RouteLLM's BERT router, and the project does not reproduce RouteLLM's published results.

The GUI is a separate demonstration of RouteLLM 0.2.0's built-in BERT router. It uses the package's preference-trained checkpoint and local answer models. Its behavior and outputs are not part of the correctness-router evaluation below.

## Work completed

### Phase 0 and Phase 1

- **Phase 0:** Implemented and ran a random-router demonstration. Phase 0 was merged into the team repository through PR #1.
- **Phase 1:** Wrote a code trace of RouteLLM's controller routing, base router threshold comparison, random router, and threshold calibration. The trace is on branch `surya-phase1`; it is not in the current `surya-phase2` checkout and no Phase 1 PR is recorded here.

### Phase 2: data and correctness labels

- Added `.gitignore` rules for local virtual environments, data, results, secrets, and generated Python files.
- Implemented GSM8K and ARC answer parsing. GSM8K parsing recognizes boxed answers, `####` answers, and a last-number fallback; ARC parsing normalizes numeric and letter answer keys. The parser suite has 18 passing checks, as recorded in the project notes.
- Implemented dataset loaders for GSM8K (`main`) and ARC-Challenge. Verified split sizes:

  | Dataset | Train | Validation | Test |
  |---|---:|---:|---:|
  | GSM8K | 7,473 | — | 1,319 |
  | ARC-Challenge | 1,119 | 299 | 1,172 |

- Prepared a greedy labeling script and Colab notebook using the `gsm8k-boxed-v1` prompt template, model chat templates, batches of 16, and up to 512 new tokens.
- Built the pilot correctness CSV from 300 training rows and 200 held-out test rows. The weak and strong model output JSONLs and the CSV are local under `data/` and ignored by Git.
- Training-only correctness on the 300 pilot rows:

  | Model | Correct | Accuracy |
  |---|---:|---:|
  | Qwen2.5-1.5B-Instruct (weak) | 220 / 300 | 73.3% |
  | Qwen2.5-7B-Instruct (strong) | 272 / 300 | 90.7% |

- Prepared a deterministic 20-row review at `notes/phase2_handcheck_review.md`, sampled only from the training rows. User review and any correction decision remain pending. The hand-check also records item 6286 as ambiguous: the dataset gold counts the queen as an additional bee, while both model answers give the hive count without the queen.

### Phase 2.6: correctness router and calibration

- Classifier input is question text only. It predicts `weak_correct` using word unigrams and bigrams (`min_df=2`) with logistic regression.
- Seed 0 split the 300 training rows into 270 fit rows and 30 validation rows. No test rows or test labels were used to fit the router or choose thresholds.
- Score: `s = 1 - P(weak_correct = 1 | query)`. Route to strong when `s >= tau`.
- Validation metrics were weak: AUROC 0.4943; accuracy 22/30 (73.3%), equal to the always-weak majority baseline. The classifier was not tuned to improve this result.
- Validation-only thresholds:

  | Target strong-call share | Threshold `tau` | Validation strong calls |
  |---:|---:|---:|
  | 25% | 0.27866636 | 8 / 30 (26.7%) |
  | 50% | 0.24489202 | 15 / 30 (50.0%) |
  | 75% | 0.22884181 | 22 / 30 (73.3%) |

### Phase 2.7: held-out evaluation

The frozen evaluation ran on 200 test questions. Strong calls count as one cost unit and weak calls as zero; this is a call-count proxy, not measured money or latency. Random baselines use seeds 0, 1, and 2. A comparison is called similar only when the learned and random-mean realized shares differ by at most five percentage points.

| Target strong share | Learned realized share | Learned accuracy | Random mean share | Random mean accuracy | Accuracy gap | Share gap | Similar realized share? |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 25% | 39.5% | 83.0% | 23.0% | 76.3% | +6.67 pp | +16.50 pp | No |
| 50% | 60.0% | 87.0% | 47.5% | 81.3% | +5.67 pp | +12.50 pp | No |
| 75% | 70.0% | 87.5% | 72.3% | 86.2% | +1.33 pp | −2.33 pp | Yes |

The learned router's higher accuracy at 25% and 50% comes with a much higher strong-call share, so those results do not show a win at similar realized cost. At 75%, the learned result is comparable and is 1.33 percentage points higher than the random mean.

Additional test baselines:

| Router | Strong-call share | Accuracy |
|---|---:|---:|
| Always weak | 0.0% | 72.0% |
| Always strong | 100.0% | 92.5% |
| Oracle upper bound | 23.5% | 95.5% |

The oracle is an upper bound, not an implementable router. The 50% learned point was manually recomputed: 120 strong calls produced 113 correct answers; 80 weak calls produced 61 correct answers; `(113 + 61) / 200 = 87.0%`.

The evaluation CSV, JSON summary, plot, caption, and validation artifacts are under `results/` locally and ignored by Git. The aggregate evaluator outputs were not regenerated after the held-out evaluation.

### Phase 5: presentation, GUI, and replay app

- Built an eight-slide presentation at `presentation/RouteLLM_Style_Router_Prototype.pptx`. It credits RouteLLM, includes learned/random/always-weak/always-strong results, and states parser assumptions and limitations. The slide sources are mapped in `notes/presentation_sources.md`.
- Added a local GUI at `http://127.0.0.1:8000`. It calls RouteLLM 0.2.0's built-in `Controller.route(..., router="bert")`, then invokes the selected local Ollama Qwen answer model. Defaults: weak `qwen2.5:1.5b`, strong `qwen2.5:7b`. The route threshold UI defaults to 0.50; it is not a target-call-share calibration threshold.
- Verified the GUI end to end on: “A baker has 3 trays with 8 muffins each and sells 5. How many muffins are left?” At threshold 0.50 it selected the strong destination and returned **19 muffins left**. Both answer models are installed locally. The GUI does not save questions or answers and does not call a cloud API.
- Added a separate Streamlit replay app at `http://127.0.0.1:8501`. It steps through the 200 saved test items and shows the saved gold, weak/strong parsed answers, route, and routed correctness. It runs no models and accepts no arbitrary prompts. All 14 router/target/seed summary rows supported by the app matched `results/cost_quality.csv`.
- After explicit user approval, frozen per-item router decisions were materialized for the replay app from test prompts and existing answer outputs. No thresholds were tuned and aggregate evaluation files were not rewritten. The per-item replay file remains under ignored `results/`.

## Current GitHub and local state

- The project changes and presentation are pushed to `origin` (`https://github.com/nerdskp/EL-3.git`), branch `surya-phase2`, in commit `18c5ec2` (`Phase 5: add routed answer GUI and replay demo`).
- `data/`, `results/`, and `.venv-demo/` are not in Git. Consequently, the Streamlit replay app needs the local ignored `results/demo_predictions.json` and `results/cost_quality.csv` files to run; those files are not available from a fresh clone by themselves.
- At the time this report was written, the local branch also had one commit ahead of `origin/surya-phase2`: `493b440` (`separate files`), containing `.codex-build/` presentation inspection artifacts. That commit was not pushed.
- No PR has been opened from `surya-phase2` to the teammate's `upstream/main`.

## Remaining work and open decisions

1. Review the 20 training-only hand-check rows in `notes/phase2_handcheck_review.md`; record any corrections or confirm none. Do not use this review to revisit held-out test labels or tune the frozen router.
2. Confirm whether the team and supervisor agree that the RouteLLM-style prototype replaces the Laya-based direction.
3. Vishal's Laya result and any direct comparison are still unverified; no comparison should be claimed without results in the agreed format.
4. A recorded backup demo video has not been made.
5. The results CSV/plot/JSON and pilot data are Git-ignored. Whether to add those files to Git remains a team decision; they were not included in the push.
6. The selected GUI checkpoint and Qwen answer models are the demonstrated setup. Whether the team has formally approved the strong-model choice for the project report remains unverified.

## Limitations

- Small pilot: 300 training rows, 30 validation rows, and 200 test rows.
- One evaluated dataset family and one weak/strong model pair.
- Validation discrimination is weak (AUROC 0.4943) and validation accuracy ties the majority baseline.
- The classifier is TF-IDF plus logistic regression, not RouteLLM's BERT router.
- Labels depend on parsing model generations. Training review found parser/extraction issues, incomplete generations, and wrong-reasoning answers; these remain limitations.
- Strong-call share is a proxy only. Cost and latency were not measured.
- The live BERT GUI uses a separate preference-trained router and should not be presented as the correctness classifier or as part of the correctness-router test results.

## Key files

| File | Purpose |
|---|---|
| `src/answer_parsers.py` | GSM8K and ARC answer parsing |
| `src/load_datasets.py` | GSM8K and ARC-Challenge dataset loading |
| `scripts/generate_labels.py` | Model-answer generation for pilot labels |
| `src/router_correctness.py` | Correctness classifier and validation-only thresholds |
| `src/evaluate_routers.py` | Frozen evaluation plus per-item replay materialization |
| `results/cost_quality.csv` | Local test metrics; Git-ignored |
| `notes/phase2_handcheck_review.md` | 20-row training-only review awaiting user feedback |
| `notes/phase4_checks.md` | Test comparison and manual recomputation |
| `src/router_gui.py`, `gui/index.html` | Live RouteLLM BERT routing and local Qwen answer UI |
| `app/demo.py` | Streamlit replay for saved pilot items |
| `presentation/RouteLLM_Style_Router_Prototype.pptx` | Eight-slide presentation |
