# Run log

This log records terminal commands and their key output for this run. No model inference, dataset download, paid API call, or test-split metric calculation occurred before the preregistration freeze.

1. `cat '/Users/surya/.codex/attachments/62ce4555-b0eb-44f5-9687-947a9592d4b4/Pasted text.txt'` — read the autonomous task instructions.
2. `cd ~/EL-3 && git branch --show-current && git status --short && cat .gitignore 2>/dev/null; echo "--- end ---"` — branch `surya-phase2`; untracked `notes/phase3_router.md` and `src/router_correctness.py`; ignore rules include `.venv/`, `data/`, `results/`, `.env`, Python cache files, and `.DS_Store`.
3. `cat CLAUDE.md && cat AGENTS.md` — both instruction files contain the same project rules and phase status.
4. `cmp -s CLAUDE.md AGENTS.md; ... rg -n -C 3 'routing_pilot\.csv|split|test_rows_used|train_test_split|test' src/router_correctness.py notes/phase3_router.md; cat ...` — files identical; training loader filters `split == train`; `test_rows_used` was hardcoded at source line 125; thresholds are validation-only.
5. `ls -l ...; rg --files ...; if [ -f /mnt/skills/public/pptx/SKILL.md ] ...` — `notes/run_log.md`, `notes/decisions.md`, and `presentation/` were absent; required data, parser, thresholds, router note, README, and document were present; `/mnt/skills/public/pptx/SKILL.md` was unavailable.
6. `cat '/Users/surya/.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/SKILL.md'` — read the installed presentation skill; it specifies Artifact Tool authoring and review.
7. `~/routellm-clone/.venv/bin/python -c 'import sys, numpy, sklearn, matplotlib; ...' && ... CSV row-count check` — first command stopped because `matplotlib` was missing, so the `&&`-chained row-count command did not run.
8. `rg -n 'routing_pilot\.csv|DictReader|read_csv|split|test_rows_used|weak_correct|strong_correct' src scripts; cat results/phase3_thresholds.json; sed ... docs/document.md; git log --oneline -6; git remote -v; git status --short` — confirmed only router loader/calibration paths in `src/router_correctness.py`; current branch history and `origin`/`upstream` remotes inspected; no test metrics computed.
9. `~/routellm-clone/.venv/bin/python -m pip install matplotlib` — failed because the restricted shell could not resolve PyPI; no package was installed by this attempt.
10. `~/routellm-clone/.venv/bin/python -m pip install matplotlib` with network access enabled after user authorization — installed `matplotlib 3.11.2` and its dependencies successfully.
11. `~/routellm-clone/.venv/bin/python -c 'import sys, numpy, sklearn, matplotlib; ...' && ... CSV row-count check` — verified Python prefix under `~/routellm-clone/.venv`, NumPy 2.5.4, scikit-learn 1.9.1, matplotlib 3.11.2; CSV columns are `query, weak_correct, strong_correct, split`; split counts are train 300, test 200. Only split counts were read from the CSV.
12. `rg -n 'routing_pilot\.csv|DictReader|read_csv|split|test_rows_used|weak_correct|strong_correct' src scripts; ...` — the router accesses only `query` and `weak_correct` after retaining train rows; `test_rows_used` literal identified for correction.
13. `~/routellm-clone/.venv/bin/python src/router_correctness.py` — training rows 300; fit 270; validation 30; validation thresholds unchanged: 0.27866636 (8/30), 0.24489202 (15/30), 0.22884181 (22/30); computed test rows used: 0.
14. Training-only validation-check Python heredoc using `load_training_rows`, seed-0 stratification, AUROC, accuracy, and TF-IDF coefficients — validation AUROC 0.494318; classifier accuracy 0.733333; always-weak majority accuracy 0.733333; difference 0.0; wrote `results/phase3_validation_checks.json`. The example used the first validation row and 50% threshold; decision was weak because `s=0.210910 < tau=0.244892`.
15. `git status --short && git diff --stat upstream/main...HEAD && git check-ignore -v ...` — only the intended untracked phase 2.6 files were present; both JSON result files are ignored by `.gitignore`.
16. Credential-pattern scan over the repository — one false-positive path, `Datasets/drop.md`; a redacted inspection confirmed the match is ordinary prose about dataset normalization, not a credential.
17. `git add -- src/router_correctness.py notes/phase3_router.md notes/run_log.md notes/decisions.md` — first attempt was denied because sandbox permissions made `.git/index` read-only; the same explicit-path operation succeeded with sandbox escalation after authorization.
18. Pre-commit `git status --short && git diff --stat upstream/main...HEAD && git diff --cached --stat && ...` — staged exactly `notes/decisions.md`, `notes/phase3_router.md`, `notes/run_log.md`, and `src/router_correctness.py`; staged-path credential scan returned no matches.
19. `git commit -m 'Phase 3: correctness router trained on training split only'` — commit `80c041a`, four files, 243 insertions.
20. `shasum -a 256 src/router_correctness.py src/answer_parsers.py results/phase3_thresholds.json` — recorded in `notes/prereg_2_7.md` before test evaluation.
21. `~/routellm-clone/.venv/bin/python -m py_compile src/evaluate_routers.py src/router_correctness.py && shasum -a 256 ...` — evaluator and frozen router compiled; all three preregistered checksums still matched before evaluation.
22. `~/routellm-clone/.venv/bin/python src/evaluate_routers.py` — ran the held-out evaluation once on 200 test items; wrote the CSV, JSON summary, PNG, and caption. Learned realized shares/accuracies were 0.395/0.830, 0.600/0.870, and 0.700/0.875. Same-target random means were shares/accuracies 0.230/0.763333, 0.475/0.813333, and 0.723333/0.861667. Only the 75% target was within 5 percentage points; its accuracy gap was +0.013333.
23. `cat results/cost_quality.csv; cat results/test_summary.json; cat results/cost_quality_caption.txt; ls -l ...` — confirmed the expected files exist and reviewed the generated rows; no evaluation rerun.
24. First manual-check Python command using `from src.evaluate_routers import ...` — import failed because the evaluator is intended to run with `src/` on `sys.path`; it failed before reading test rows and did not change code or outputs.
25. Manual-check Python heredoc with `PYTHONPATH=src` — recomputed the learned 50% row from the frozen model and raw test rows: 120 strong calls; 113 correct among those; 61 correct among 80 weak-routed rows; total 174/200 = 0.870.
26. CSV/JSON consistency Python check — all 17 CSV rows matched the JSON rows field-for-field; printed the 3 target-share accuracy and realized-share gaps.
27. `view_image` on `results/cost_quality.png` — visually inspected the plot; title, axes, legend, learned line, random mean and band, always-model points, and oracle upper bound are visible without clipping.
28. `grep -n -A 30 'class BERTRouter' .../routellm/routers.py` — initially targeted the wrong package path; the installed source has `routers/routers.py`.
29. Python module path lookup and `find ... -name routers.py` — confirmed the package at `/Users/surya/routellm-clone/.venv/lib/python3.14/site-packages/routellm/` and source at `routers/routers.py`.
30. `grep -n -A 30 'class BERTRouter' .../routellm/routers/routers.py` — verified lines 106–130 load a three-label sequence classifier, softmax logits, sum labels 1 and 2, and return `1 - binary_prob` (the probability of label 0). The installed code does not establish label semantics.
31. `rg -n -i 'arena|preference|battle|strong_win_rate|human' .../site-packages/routellm` — the installed package source did not contain evidence for training labels; checked the upstream lm-sys README and paper as primary sources before describing preference-data training.
32. Upstream source lookup via web search — official lm-sys RouteLLM README and paper confirm the preference-data description; link recorded in documentation and slide notes.
33. `rg --files .../skills/presentations | rg ...` and reading the installed implementation, quick-start, native-evidence, finalization, and style documents — established the Artifact Tool local PPTX workflow, editable native-table requirement, speaker-note source support, and finalization checks.
34. `rg -n ... artifact_tool_docs ...; command -v fc-list && fc-list | head -12` — found the speaker-notes, table, shape, and font APIs; verified Verdana is available. Fontconfig printed cache-permission warnings, but font discovery succeeded.
35. `sed -n ... rich-text.spec.md; sed -n ... tables.spec.md` — confirmed supported text styling and native table cell styling APIs.
36. `mkdir -p .codex-build presentation` — created private build and presentation output directories.
37. `node container_tools/mark_artifact_operation_started.mjs --operation-kind create --expected-output-count 1 --output-format pptx` — authoring operation marker succeeded.
38. `ln -s .../node_modules .codex-build/node_modules && .../node ... .codex-build/build_deck.mjs` — generated draft and slide renders, but finalization failed because `RUNTIME_NODE_MODULES` was not set in the finalizer subprocess; no final PPTX was written by this attempt.
39. Reran the deck builder with `RUNTIME_NODE_MODULES` and `RUNTIME_PYTHON` set to the workspace dependency paths — finalized `/Users/surya/EL-3/presentation/RouteLLM_Style_Router_Prototype.pptx`, 8 slides, Verdana, native table on slide 7; integrity, layout, and first-party import checks passed with no findings. Final SHA-256 `c09b5707a955adcca734c08bad76d5153396f6056d8ef9b8eed4a3ad87b6a76a`.
40. `view_image` on `.codex-build/deck-montage.png`, slides 1–8 — inspected overall flow and each slide at full size; no clipping or overlap found. Slide 6 uses the requested results PNG and caption; slide 7 uses a native PowerPoint table.
41. `git status --short && git diff --stat upstream/main...HEAD` — only expected documentation, notes, evaluator, build temp, and presentation output appeared; no data or virtual-environment path was staged.
42. `git ls-files -v CLAUDE.md AGENTS.md; ... git check-ignore -v ...` — discovered both instruction files are untracked and excluded by local `.git/info/exclude`; later explicit force-add is required to include the requested updated copies.
43. `git add -- src/evaluate_routers.py && ...` — staged only the evaluator; staged-path token scan returned no matches. The Git index write required sandbox escalation.
44. `git commit -m 'Phase 2.7: evaluate correctness routers on held-out test'` — commit `660e0c3`, one file changed, 284 insertions.

## Bug fixes

- Before the freeze, replaced the hardcoded `test_rows_used: 0` with a count computed from the split tags on the exact fit and validation rows passed to model fitting and calibration. Reason: the audit required the field to reflect actual rows used. Recalibration produced the same validation thresholds and still counted zero test rows. This was an audit correction, not tuning.
- No test-driven changes to router, parser, thresholds, or evaluator logic were made. The failed manual-check import was corrected by setting `PYTHONPATH=src`; it was an invocation issue, not a code bug.

## Leakage and integrity check

- The only router CSV open is `Path(csv_path).open(...)` in `load_training_rows`; `csv.DictReader` iterates it. For each row, the loader reads `split` first and immediately continues unless it equals `train`. It reads `query` and `weak_correct` only after that filter. It never reads `strong_correct`.
- `fit_and_calibrate` passes only the loaded training arrays into the seeded 90/10 split. `test_rows_used` now sums the `test` split tags among the exact fit and validation rows passed to fitting/calibration; it is computed as 0, not a literal.
- No router training or calibration code path reads test query text or test labels. The pre-freeze integrity check read only the split column to confirm 300 train and 200 test records.
- The CSV schema has no `item_id` or `query_id`, so the validation example is identified by deterministic validation position and query excerpt.
- AUROC is 0.494318, at or below the 0.55 warning threshold. The classifier does not show useful discrimination on this 30-row validation sample; it is not changed. Accuracy ties the always-weak majority baseline at 0.733333 (difference 0).
- Top feature weights contain a few task terms (`pounds`, `price`, `spent`, `degrees`) but many common words (`as`, `their`, `he`, `his`, `for`); they look noisy rather than like clear correctness signal. No causal interpretation is claimed.
- Freeze commit: `80c041a` (`Phase 3: correctness router trained on training split only`).
