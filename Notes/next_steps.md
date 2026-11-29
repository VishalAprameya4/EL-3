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
- [ ] GPU check after reboot → timing test (`--limit 200`) → overnight labelling runs
- [ ] split script (train/dev/test by label, twin clusters together) → labels file for Vishal
- [ ] real `route()`: wraps Vishal's checkpoint + app rules (non-English, too long, >2 s fallback, empty)
- [ ] plug `route()` into the app, keep `run_log.md` up to date

**Vishal – grading + Laya training**
- [ ] hand check 100 train-side answers (`grade_answers.py --handcheck 100`), fix rules, decide "2007" vs "June 29, 2007"
- [ ] Laya training: 2-option `choice` format, full fine-tune, 3 seeds, best on dev, option-order flip test
- [ ] calibration on dev only: temperature + thresholds for 10/25/50/75/90 % → `thresholds.json`
- [ ] hands back: checkpoint + `thresholds.json` (formats in `interfaces.md`)
- [ ] later: hand-grade 50 WildChat sanity answers
- brief: `laya_training_brief.md`. Can start now on `data/labels/fake_labels.jsonl` (`scripts/make_fake_labels.py`); real training once labelling is done

**Sudeepti – app**
- [ ] Streamlit app with a fake `route()` (spec: `ui_spec.md`)

**Surya – baselines + evaluation**
- [ ] random + TF-IDF baselines, eval script, pass marks, WildChat sanity set

**Slides – everyone**

## Before the test run
- [ ] commit pass marks
- [ ] freeze test split

## Open questions
- none right now – add here as they come up
