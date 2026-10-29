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

## Leakage and integrity check

- The only router CSV open is `Path(csv_path).open(...)` in `load_training_rows`; `csv.DictReader` iterates it. For each row, the loader reads `split` first and immediately continues unless it equals `train`. It reads `query` and `weak_correct` only after that filter. It never reads `strong_correct`.
- `fit_and_calibrate` passes only the loaded training arrays into the seeded 90/10 split. `test_rows_used` now sums the `test` split tags among the exact fit and validation rows passed to fitting/calibration; it is computed as 0, not a literal.
- No router training or calibration code path reads test query text or test labels. The pre-freeze integrity check read only the split column to confirm 300 train and 200 test records.
- The CSV schema has no `item_id` or `query_id`, so the validation example is identified by deterministic validation position and query excerpt.
- AUROC is 0.494318, at or below the 0.55 warning threshold. The classifier does not show useful discrimination on this 30-row validation sample; it is not changed. Accuracy ties the always-weak majority baseline at 0.733333 (difference 0).
- Top feature weights contain a few task terms (`pounds`, `price`, `spent`, `degrees`) but many common words (`as`, `their`, `he`, `his`, `for`); they look noisy rather than like clear correctness signal. No causal interpretation is claimed.
