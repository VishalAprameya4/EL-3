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

## Calibration
- Laya is over-confident out of the box
- we fit temperature + thresholds on **our own dev split** (not Laya's built-in slice)
- thresholds for 10% … 90% strong share

## Hardware
- RTX 3050 6 GB – can't fit 7B + 1.5B + Laya on GPU together
- plan: Laya on **CPU**, both Qwens on GPU
- need to measure this before committing
