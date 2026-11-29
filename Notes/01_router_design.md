# Router design

## Input / output
- input: the **latest user message only** (no chat history in v1 – maybe later)
- output: a score = P(strong needed), then a threshold turns it into weak/strong

## What "strong needed" means
weak got it wrong **and** strong got it right. Everything else → weak:
- both right → weak is cheaper
- both wrong → 7B won't help anyway
- weak right, strong wrong → obviously weak

(this is basically "smallest model that answers correctly")

## How we ask Laya
- a 2-option **choice** question ("weak is enough" / "needs strong"), not a yes/no `noul` – noul has a known bug where it follows the option wording (#156)
- shuffle option order during training
- at the end, test with options flipped to see if answers change

## Training
- laya **0.5.6**, own venv, version pinned (only use Apache-2.0 parts, not the Vega/vegaml stuff)
- **full fine-tune**
- **3 seeds**, pick the best on dev, keep all 3 loss curves for the report (fine-tuning is known to stall on some seeds)

## Which checkpoint?
Three options: English `laya` (~421M, ~320 tokens of input), multilingual (322M, longer input), typed-decisions.
Plan:
1. measure token lengths of our questions
2. check which ones actually fine-tune on 6 GB
3. train the ones that fit, pick on **dev only**

Token lengths (2026-11-29, Laya tokenizer, ~120 random questions per dataset):
| dataset | median | p90 | max | over 320 |
|---|---|---|---|---|
| TriviaQA | 14 | 21 | 28 | 0% |
| NQ-Open | 10 | 13 | 22 | 0% |
| GSM8K | 56 | 84 | 118 | 0% |
| MATH (algebra + number theory) | 33 | 83 | 531 | 3% |
| MMLU-Pro general (with options) | 165 | 297 | 567 | 9% |
| MMLU-Pro business/econ | 134 | 223 | 398 | 2% |
| FinKnow (with options) | 62 | 126 | 207 | 0% |

→ English checkpoint's ~320 limit is fine for almost everything. Only long MMLU-Pro MCQs get cut. Real chat messages (WildChat) still to check.

## Calibration
- Laya is over-confident out of the box
- we fit temperature + thresholds on **our own dev split** (not Laya's built-in slice)
- thresholds for 10% … 90% strong share

## Hardware
- tested 2026-11-29 on the 6 GB RTX 3050: 7B (4.6 GB) + 1.5B (1.1 GB) don't both fit on the GPU, even with flash attention + q8 KV cache
  - context 4096 → loading one kicks the other out (~6–8 s reload)
  - context 2048 → both stay loaded, 1.5B runs ~93% on CPU
- **dev laptop (6 GB):** 7B on GPU, 1.5B + Laya on CPU, context 2048
- **demo machine (friend's 8 GB):** both Qwens should fit on GPU – still to test there
- labelling isn't affected: one model at a time, full GPU
- latency numbers for the report (pass mark c) come from the demo machine
- TODO: small hardware-check script that finds the biggest context where both stay on GPU and saves it to a config file
