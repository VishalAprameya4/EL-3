# CLAUDE.md: RouteLLM-Style Router Prototype

Context for any coding assistant working on this project (Codex, Claude Code, or other). Read it fully before acting. Save it as `CLAUDE.md` and also as `AGENTS.md` in the repo root, because Codex reads `AGENTS.md` by default. Keep the two copies identical.

Status reflects only what has been verified in the terminal. Anything not listed under "Done" is not done.

---

## 1. The idea

Running a large language model on every question is expensive. A small model is cheap and answers many questions correctly. A **router** looks at a question before any model answers it and decides which model should handle it:

- If the small (weak) model is likely to be right, it answers.
- Otherwise the question goes to a larger (strong) model.

The goal is to keep most of the strong model's quality while sending fewer questions to it. We measure this as a cost-quality trade-off.

**What is borrowed and what is ours.**

- The architecture and framework are **RouteLLM** (lm-sys, package `routellm` version 0.2.0). Credit it on every slide and in every README.
- RouteLLM's built-in routers learn from **human preference** labels (Chatbot Arena). Our prototype learns from **correctness** labels: did the small model get the GSM8K or ARC question right, checked against the gold answer?
- This is a **scaled-down reimplementation inspired by RouteLLM**. It is not a reproduction of RouteLLM's published results, and no slide may say so.

**Why this is a prototype.** It uses a small training set, one dataset family (math and science multiple choice), and one weak/strong model pair. Results describe that setup only.

---

## 2. Repositories and locations

| Location | What it is | Rule |
|---|---|---|
| `~/EL-3` | Git repository for the team. `origin` = `nerdskp/EL-3` (Surya's fork). `upstream` = `VishalAprameya4/EL-3` (teammate's repo). | All branches, commits, and PRs. |
| `~/routellm-clone` | Separate project. Holds `.venv` (Python 3.14.7) with `routellm` 0.2.0 installed. | Use its Python environment and read its installed package. **Never commit `.venv/`.** Nothing is pushed from here. |
| `~/EL-JEV` | Earlier Laya project. | Out of scope for this prototype. Do not edit. |

To run Python against RouteLLM while working in `~/EL-3`:

```bash
cd ~/EL-3
source ~/routellm-clone/.venv/bin/activate
python -c "import routellm, sys; print(sys.prefix)"   # should print a path under ~/routellm-clone/.venv
```

The `routellm` source we read is at `~/routellm-clone/.venv/lib/python3.14/site-packages/routellm/`. Line numbers in notes refer to this installed version only.

---

## 3. Done (verified)

| Item | Evidence |
|---|---|
| RouteLLM 0.2.0 installed in `~/routellm-clone/.venv` | `pip show routellm` output: Version 0.2.0, install location confirmed |
| Phase 0: random-router script runs | `src/phase0_random.py` printed routing decisions for five prompts: four to `gpt-4o-mini`, one to `gpt-4o`. The random router ignores the prompt. |
| Phase 0 merged into the team repo | PR #1 (`nerdskp:surya-phase0` to `VishalAprameya4:main`), merge commit `837695b` on `upstream/main` |
| Phase 0 notes exist | `notes/phase0_routellm_basics.md` (merged with PR #1) |
| Phase 1 code trace written and checked against source | `notes/phase1_code_trace.md` on branch `surya-phase1` (fork). Latest commit `778ffdf`. Lines checked: `controller.py` 66-72 (router instantiation at line 70), 105-113 (`_get_routed_model_for_completion`, last-message routing, `model_counts`), 130-135 (`route()`, delegation at line 135); `routers.py` 38-46 (`Router.route()`, comparison at line 42), 245-258 (`RandomRouter` at 247, `ROUTER_CLS` at 256); `calibrate_threshold.py` line 25, 48-52, 55 (quantile threshold). PR not yet opened. |
| Phase 2 branch and `.gitignore` | Branch is `surya-phase2`. Commit `8b9945a` adds `.gitignore` entries for `.venv/`, `data/`, `results/`, `.env`, `__pycache__/`, `*.pyc`, and `.DS_Store`. A dummy file under `data/` produced no status output and was deleted. |
| Parser implementation and tests | `src/answer_parsers.py` implements GSM8K boxed/hash/fallback numeric parsing and ARC letter parsing. `tests/test_answer_parsers.py` passes all 18 tests using `~/routellm-clone/.venv`. `gsm8k_number_format` identifies the rule used. |
| Dataset loader | `src/load_datasets.py` loaded `openai/gsm8k` (`main`) and `allenai/ai2_arc` (`ARC-Challenge`) and printed split counts matching the expected counts: GSM8K train 7,473/test 1,319; ARC-Challenge train 1,119/validation 299/test 1,172. |
| Labeling pipeline and Colab notebook prepared | `scripts/generate_labels.py`, `notebooks/generate_labels_colab.ipynb`, and `notes/phase2_pipeline.md` exist. The script compiled with `python -m py_compile`; the notebook parsed as valid JSON. The script uses greedy decoding, left-padded batches of 16, max 512 new tokens, model chat templates, and the shared parser. |
| Phase 2 sections 2.1–2.5: training-only checks | Four JSONL files are present for Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct using prompt version `gsm8k-boxed-v1`. `data/routing_pilot.csv` exists, has columns `query, weak_correct, strong_correct, split`, is ignored by Git, and contains 300 training rows plus 200 test rows. No rows were dropped; split/label/query checks passed; `(item_id, split)` keys are unique. The 20-row hand-check sample uses training items only and was shown to the user. |
| Training-only metrics | Weak accuracy: 220/300 (0.7333). Strong accuracy: 272/300 (0.9067). There are 25 training rows where both predictions differ from the dataset's parsed gold answer. These are training-split metrics. |
| Phase 2 section 2.6: correctness router and validation checks | `src/router_correctness.py` fits TF-IDF word unigrams/bigrams (`min_df=2`) plus logistic regression on 270 training rows and calibrates on 30 training rows. Validation AUROC is 0.4943; classifier and always-weak accuracy are both 0.7333. `results/phase3_validation_checks.json` records metrics and features. `results/phase3_thresholds.json` records validation-only thresholds 0.27866636 (8/30), 0.24489202 (15/30), and 0.22884181 (22/30). `test_rows_used` is computed from rows passed to fitting/calibration and equals 0. |
| Phase 2 section 2.7: held-out evaluation | `src/evaluate_routers.py` ran once on 200 test items after freeze commit `80c041a`. At target shares 25%, 50%, and 75%, learned realized shares/accuracies are 39.5%/83.0%, 60.0%/87.0%, and 70.0%/87.5%. Under the preregistered 5-percentage-point comparability rule, it beats the random mean only at the 75% target, by 1.33 percentage points. The local CSV, JSON, and PNG are in Git-ignored `results/`. |

### Facts from the team's EDA notes (on `upstream/main`)

- GSM8K: train 7,473; test 1,319. No missing values in the training split. The answer's final number follows `####`.
- ARC-Challenge: train 1,119; validation 299; test 1,172. Some answer keys use numbers (1-4) and others use letters (A-D). The parser must normalize both.
- ARC-Easy: 2,251 train and 2,376 test, from the public dataset card. **Not reviewed by the team.**
- DROP, IFEval, MBPP, MMLU-Pro: documented but out of scope for the prototype.

---

## 4. Current status and remaining work

Work in order. Do not skip ahead.

### Phase 2 status

Sections 2.1–2.7 are complete. A new 20-row training-only hand-check review is prepared at `notes/phase2_handcheck_review.md`; user review and any correction decision remain pending. The test results and hand recomputation are in `notes/phase4_checks.md`; test-derived summaries are local because `results/` is Git-ignored.

### Presentation and remaining work

- The eight-slide presentation is built at `presentation/RouteLLM_Style_Router_Prototype.pptx` from verified outputs. It credits RouteLLM (lm-sys) and does not claim a reproduction of RouteLLM results. Sources are mapped in `notes/presentation_sources.md`.
- The user explicitly approved committing and pushing the presentation deck with the current project changes on 2026-10-30.
- The GUI uses RouteLLM 0.2.0's built-in BERT router through `Controller.route()`, then generates an answer from the selected local Qwen model through Ollama. Both answer models are installed. The sample baker question routed to Qwen2.5-7B-Instruct and returned 19 muffins. Questions and answers are not saved, and no cloud API is used. Details are in `notes/phase5_gui.md`. A recorded backup demo is not done.
- A deterministic 20-row training-only review is prepared in `notes/phase2_handcheck_review.md`; user review remains pending.
- The Streamlit replay app at `app/demo.py` is built in the separate `.venv-demo/` and is running at `http://127.0.0.1:8501`. After explicit user approval, frozen per-item routes were materialized for replay; aggregate held-out results were not rewritten. The app displays precomputed answers, accepts no arbitrary prompts, and runs no models or external APIs. See `notes/phase5_demo.md`. A recorded backup video remains not done.

### Presentation and remaining work

- Build slides only from verified repository outputs. Credit RouteLLM (lm-sys) and do not claim a reproduction of its published results.
- The deck is included in the user-approved current push. A recorded backup video is not done. The Streamlit replay app is built; its frozen route predictions were materialized after the user's approval.

### Parallel track: Vishal (Laya)

Vishal's Laya router result has not been verified here. Compare it only if he provides results in the agreed format; otherwise say so in the slides.

## 5. Deadlines

- Vishal's Laya deadline: **Tuesday, October 28, 10:00 am.**
- Prototype cut-off: **Tuesday, October 28, 12:00 pm.**
- Presentation: **Wednesday, October 29, 2026.**

The original October 28 cutoffs have passed. The presentation date is October 29, 2026.

---

## 6. Team decisions and items not verified

1. **Scope.** Has the team and supervisor agreed that the project is now a RouteLLM-style prototype, not the Laya-based router? Record the answer in the README.
2. **Labelled data source.** Current pilot labels and the generating process are documented in `notes/phase2_pipeline.md`; independent data-teammate provenance is not verified.
3. **Weak model.** The pilot uses Qwen2.5-1.5B-Instruct.
4. **Strong model.** The pilot uses Qwen2.5-7B-Instruct; the prepared labeling notebook runs the pilot in Colab.
5. **Training count.** The current pilot uses 300 training rows.
6. **`results/` in Git.** Results are Git-ignored. No team approval to commit them is recorded, so keep them local.

---

## 7. Rules for the assistant

### Honesty
- Credit RouteLLM everywhere it is used. Label each component as "reimplemented from RouteLLM" or "ours".
- Never present the clone as original research or as a reproduction of RouteLLM's results.
- Do not claim a file exists, a command succeeded, a PR merged, a metric was achieved, or a dataset has been labelled unless command output confirms it.
- Every number on a slide must trace to a row in a CSV produced by code in the repo.
- Read the installed package before writing claims about it. Cite file and line. Do not write line numbers or code from memory.
- Report weak results as weak. A clear limitation is better than an unsupported claim.

### Known unverified claims (do not use until checked)
- The BERT-router section of `notes/phase0_routellm_basics.md` (claims about the `1 - binary_prob` formula and about its meaning). Not checked against the installed source. Check it with `grep -n "class BERTRouter" -A 30` in `routers.py` before any slide uses it.
- The ARC-Easy counts (from the public dataset card, not the team's review).

### Evaluation integrity
- The test split is never used for training, threshold selection, prompt selection, parser debugging, or iterative tuning. It is used once, in Phase 4.
- Thresholds and temperatures come from validation data only.
- Splits are made by question. No question appears in both train and test.

### Git hygiene
- Create one branch per phase, from `upstream/main`: `surya-phaseN`.
- Before every commit, run `git status` and `git diff --stat upstream/main...HEAD`. Stop if the list contains `.venv/`, `data/`, `results/` (unless agreed), `.env`, or anything containing an API key.
- Never commit API keys. Use environment variables.
- Push only to `origin` (`nerdskp/EL-3`). Never push to `upstream`.
- PRs target `VishalAprameya4/EL-3`, base `main`, head `nerdskp:surya-phaseN`.

### Working style
- One step at a time. Give the exact command, wait for the output, then continue.
- Ask for pasted output before declaring any step complete.
- Do not run long GPU jobs, large downloads, or paid API calls without asking first, and state the expected cost or runtime.
- Do not edit `~/EL-JEV`, or anything under `~/routellm-clone` other than reading the installed package.
- If a step is not done, say so plainly.

### Terminal notes
- Do not paste `# comments` into zsh. Zsh can treat them as arguments.
- `routellm.controller` fails at import unless `OPENAI_API_KEY` is set. For the `random` router a placeholder value is enough. For `mf` and `sw_ranking`, a real key is needed for embeddings. Set keys in the shell or in a git-ignored `.env`.
- To exit Vim without saving: `Esc`, then `:q!`.

---

## 8. Next command when this file is loaded

Ask the user for the output of:

```bash
cd ~/EL-3 && git branch --show-current && git status --short && cat .gitignore 2>/dev/null; echo "--- end ---"
```

Then, depending on the result:
- If the branch is `surya-phase2` and `.gitignore` is missing or incomplete, start Phase 2 step 1.
- If the branch is `surya-phase1`, switch to `surya-phase2` only after confirming the Phase 1 work is committed and pushed.
- If there are uncommitted changes, stop and ask before doing anything else.
