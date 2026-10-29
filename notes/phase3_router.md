# Phase 3 router: score and calibration protocol

This is an **ours** correctness-based classifier inspired by RouteLLM's router architecture; it is not a reproduction of RouteLLM's BERT router or published results.

## Inputs, target, and model

- Input: query text only.
- Target: `weak_correct` (`1` when the weak model's parsed answer matches the GSM8K gold answer; otherwise `0`).
- Classifier: scikit-learn logistic regression on TF-IDF word features with unigram and bigram ranges and `min_df=2`.
- Split: use rows marked `train` only. Split them 90/10 with a fixed random seed and stratification on `weak_correct`. Fit the vectorizer and classifier on the 90% fit partition; use the 10% validation partition only for calibration.

## Score direction and routing rule

The classifier estimates `p_weak = P(weak_correct = 1 | query)`. Define the routing score as `s = 1 - p_weak`, an estimate that the weak model will be wrong. Route to the strong model when `s >= tau`; otherwise route to the weak model. Higher `s` therefore means a greater likelihood of sending the query to the strong model.

## Threshold calibration

Calibrate target strong-call shares of 25%, 50%, and 75% using validation scores only. For each target share `q`, set `tau` to the empirical quantile `quantile(s_validation, 1 - q)` using NumPy's default linear quantile method. Route strong for scores greater than or equal to `tau`. Because the validation set is finite and scores can tie, record the actual validation strong-call count and share; these may differ slightly from the target. Do not load or inspect test labels during fitting or calibration.

The calibration output is `results/phase3_thresholds.json`; it records the model settings, seed, fit/validation sizes, target shares, thresholds, and realized validation call shares. `test_rows_used` is computed from the split tags of rows actually passed to fitting and calibration. The loader filters to `train` rows before reading query text or correctness labels, so the computed count is zero.

## Training-only calibration run

With seed 0, the 300 training rows split into 270 fit rows and 30 validation rows. The validation-only thresholds were:

| Target strong-call share | `tau` | Validation strong calls | Realized validation share |
|---:|---:|---:|---:|
| 25% | 0.27866636 | 8 / 30 | 26.7% |
| 50% | 0.24489202 | 15 / 30 | 50.0% |
| 75% | 0.22884181 | 22 / 30 | 73.3% |

The first and third realized shares differ slightly from their targets because validation has only 30 items and the score quantiles are discrete. No test rows or labels were used in this run.
