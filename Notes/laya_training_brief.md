# Laya training – brief for Vishal

Your part: take the labels file, fine-tune Laya to predict "does this message need 7B?", calibrate it on dev, hand back a checkpoint + `thresholds.json`.
Background: `01_router_design.md` (design), `06_laya_findings.md` (gotchas), `03_evaluation.md` (how it's judged).

## The task in one line
Input = one user message. Output = P(strong needed) – the chance that **1.5B gets it wrong AND 7B gets it right** (`strong_needed = 1`).
Expect only ~15–25% of rows to be 1. That's fine, the thresholds handle the balance.

## Setup (once)
```bash
git switch phase3 && git pull
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt               # laya 0.5.6 – do NOT install vegaml-learn (non-commercial)
python scripts/download_datasets.py           # ~84 MB
python scripts/build_pool.py
python scripts/make_sample.py
python scripts/make_fake_labels.py            # -> data/labels/fake_labels.jsonl
```
Base checkpoint: `convaiinnovations/laya` (English), revision `246177e5cb70334c9831c0730864a93c836aac8f` – pin it.

## Input file
- **now:** `data/labels/fake_labels.jsonl` – FAKE (random labels, `"fake": true`). Only for building + testing the code. Its numbers mean nothing.
- **later:** `data/labels/labels.jsonl` from Pavan's split script, same columns (`interfaces.md` §1) + `cluster_id`.
- use `split == "train"` to train, `split == "dev"` for everything else. **Never open `split == "test"`** – not for checking, not for tuning, nothing. Surya runs test once at the end.

## Turning a row into Laya format
Laya trains on JSONL rows `{state, questions, expected}` (checked in the installed package, `laya/train.py`):
```json
{"state": "<message>",
 "questions": {"route": {"type": "choice",
                          "instructions": "<the router question>",
                          "criteria": {"weak": "<text for weak>", "strong": "<text for strong>"}}},
 "expected": {"route": "strong"}}
```
- `expected` = `"strong"` if `strong_needed == 1` else `"weak"`
- **choice, not `noul`** – noul follows option wording (#156)
- criteria as a **dict** (label → description), not a list – training and inference must render options the same way
- pick the instruction + option wording once and **save it in `config/router_question.json`**. Pavan's `route()` reads the same file. Change it = retrain.

## Training
`laya.train.finetune(data, model_dir, output_dir, config=TrainConfig(...))` (or the `laya-train` CLI).
- **full fine-tune** (`freeze_encoder=False`, the default)
- `shuffle_options=("choice",)` – shuffles option order each epoch (cuts the order-flip problem)
- **3 seeds:** `seed=0, 1, 2`, everything else identical. Keep all 3 loss curves for the report.
- start from the defaults (4 epochs, effective batch 64, `loss="rlcd"`); only change things based on **dev** results, and write down what you changed and why
- watch the collapse warning (#963): predictions stuck at the class prior = the run failed, even if it "finished". Note which seeds collapsed.
- 6 GB GPU: try `laya.train.dry_run(...)` first; if it runs out of memory, lower `micro_batch` and raise `grad_accum` (same effective batch)
- long messages: Laya sees ~320 tokens of input. Agree with Pavan on ONE truncation rule (we planned "keep start + end") and use it in training and `route()` both.

## Calibration – on OUR dev split
- `finetune` calibrates on a slice of the *training* file by default (`calib_frac=0.1`). We agreed **not** to rely on that.
- after training: run the model on all dev rows → raw scores → fit the temperature on dev (`laya.fit_one_temperature` / `fit_temperature_map` with dev records)
- thresholds: for each target strong share s in 10 / 25 / 50 / 75 / 90 %, threshold = the score above which a share s of dev messages fall (i.e. the (1 − s) quantile of calibrated P(strong) on dev)
- write `thresholds.json` in the `interfaces.md` §3 format: `{"0.10": …, "0.25": …, "0.50": …, "0.75": …, "0.90": …}`

## Picking the best seed (dev only)
Main number: **dev accuracy of the routed system at 25 / 50 / 75 % strong share** (a message counts as right if the model it was sent to got it right) – same thing the test pass mark uses. AUROC of P(strong) as a second number. Pick the seed with the best average; ties → lower dev calibration error.

## Option-order flip test
On dev: score every message with options in the normal order and reversed. Report the % of messages whose weak/strong decision flips (at the 50 % threshold). Goal: low single digits.

## What you hand back
```
artifacts/laya_router/seed0/ seed1/ seed2/      # laya.load()-able checkpoints
artifacts/laya_router/best -> seedN             # the chosen one
artifacts/laya_router/thresholds.json
artifacts/laya_router/training_report.json      # per seed: loss curve, dev accuracy @25/50/75, AUROC, ECE before/after temp, flip rate, collapsed yes/no, chosen seed + why
config/router_question.json                     # committed
scripts/train_router.py                         # committed, re-runs everything from the labels file
```
`artifacts/` is git-ignored → share the checkpoint folder directly; add laya version, base revision, seeds and the labels file's line count to `Notes/run_log.md`.

## Done when
- [x] `train_router.py` runs end to end on the fake labels / `--dry-run` (numbers meaningless, just no crashes)
- [x] same on the real labels, 3 seeds (`seed0`, `seed1`, `seed2`)
- [x] best seed chosen on dev (`seed0`, raw-logit mean routed acc `0.5118`, AUROC `0.6643`), temperature + thresholds fitted on dev
- [x] flip test done (`seed0` 12.28%, `seed1` 9.62%, `seed2` 7.85%)
- [x] Pavan can `laya.load("artifacts/laya_router/best")` and get a P(strong) for a message (verified `temperature=[5.0, 1.0, 1.0]`)

## Agreed with team / documented in repo
- exact router question wording: `config/router_question.json` (`v1`, 2-option `choice`: `weak` / `strong`)
- truncation rule for long messages: shared `scripts/router_utils.truncate_message()` (deterministic head+tail preservation, 432-token state budget)
- optional future work (not run): multilingual checkpoint comparison on dev only
