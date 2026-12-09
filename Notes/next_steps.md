# Next steps

## First
- [ ] sort out the uncommitted FinQA changes on `surya-phase3-fintech`
- [ ] create `phase3` from latest `origin/main`
- [ ] share `interfaces.md` with the team
- [ ] rewrite `CLAUDE.md` / `AGENTS.md`
- [ ] new venv with laya 0.5.6, start `notes/run_log.md`

## Then 
- [ ] measure: can 1.5B + 7B both sit on the GPU? Laya speed on CPU?
- [ ] download datasets, build the pooled split
- [ ] timing pilot (~50 per group)
- [ ] full labelling run (~24 h)
- [ ] checkpoint test + fine-tune (3 seeds) + calibrate on dev

## Who does what (updated 2026-11-29)
**Pavan – data + router product**
- [x] datasets, question pool, prompt v2, labelling sample
- [x] `generate_answers.py`, first version of `grade_answers.py` + tests
- [x] GPU check after reboot → timing test (`--limit 200`) → overnight labelling runs
- [x] split script (train/dev/test by label, twin clusters together) → labels file for Vishal
- [ ] real `router.py` (`route()`): wraps Vishal's `artifacts/laya_router/best` + `thresholds.json` + `config/router_question.json` + `scripts/router_utils.truncate_message()` + app rules (non-English, too long, >2 s fallback, empty)
- [ ] plug `route()` into the app, keep `run_log.md` up to date

**Vishal – grading + Laya training**
- [x] 100-item AI-assisted train audit (`data/labels/ai_label_audit.csv`, 95/100 exact), fixed `unwrap()` delimiter-before-period bug (`GRADER_VERSION = g2`), regenerated `graded.jsonl` + `labels.jsonl` (`splits.json` frozen)
- [x] Laya training: 2-option `choice` format (`config/router_question.json`), full fine-tune, 3 seeds (`0, 1, 2`), best on dev (`seed0`), option-order flip test (`7.85%`–`12.28%`)
- [x] calibration on dev only (raw logits, `T=5.0` clamped): thresholds for 10/25/50/75/90% → `artifacts/laya_router/thresholds.json`
- [x] hands back: `artifacts/laya_router/best/` + `thresholds.json` + `training_report.json` (formats in `interfaces.md`)
- [ ] later: hand-grade 50 WildChat sanity answers (once Surya generates them)

**Sudeepti – app**
- [ ] Streamlit app with a fake `route()` (spec: `ui_spec.md`)

**Surya – baselines + evaluation**
- [x] random + TF-IDF baselines, eval script (`scripts/evaluate_test.py`), pass marks evaluated on the 900 held-out test rows (`artifacts/laya_router/test_evaluation.json`)
- [ ] WildChat sanity set (~200 messages, Claude + `llama3.1:8b` pairwise judge)

**Slides – everyone**

## Before the test run
- [ ] commit pass marks
- [ ] freeze test split

## Open questions
- none right now – add here as they come up
