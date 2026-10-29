# EL-3: RouteLLM-Style Router Prototype

This repository contains a scaled-down router prototype inspired by the RouteLLM architecture and framework from [lm-sys](https://github.com/lm-sys/RouteLLM). RouteLLM is credited as the source of the framework. This project is a correctness-label reimplementation for a small GSM8K pilot; it is **not** a reproduction of RouteLLM's published results.

## Prototype status

### Done

- Prepared and checked GSM8K and ARC-Challenge parsing and data-loading code.
- Built the local GSM8K pilot with **300 training rows** and **200 held-out test rows**. Model outputs use Qwen2.5-1.5B-Instruct as weak and Qwen2.5-7B-Instruct as strong, with greedy decoding and the same parser.
- Fit a TF-IDF plus logistic-regression classifier on 270 training rows, calibrated thresholds on 30 validation rows, and froze the router and parser before test evaluation.
- Ran the preregistered held-out evaluation once. At target strong-call shares of 25%, 50%, and 75%, the learned router's realized shares were 39.5%, 60.0%, and 70.0%. It beat the random mean at a similar realized share only at the 75% target, by **1.33 percentage points**. The other target comparisons had larger realized-share differences.
- Recorded the evaluation in `docs/document.md`, `notes/phase4_checks.md`, and the local `results/` artifacts. The results directory is Git-ignored.

### Simplifications and limitations

- RouteLLM's learned routers use preference data; this prototype predicts whether the weak model's GSM8K answer will be correct. The [lm-sys RouteLLM README](https://github.com/lm-sys/RouteLLM#routers) describes the reference routers. The installed `routellm` 0.2.0 BERT classifier is implemented in `routellm/routers/routers.py` lines 106–130.
- The router is TF-IDF plus logistic regression, a simplified alternative to RouteLLM's BERT router.
- The validation set has 30 rows and the test set has 200. Validation AUROC was 0.4943; validation accuracy was 0.7333, equal to the always-weak majority baseline.
- The evaluation covers one GSM8K pilot and one weak/strong model pair. Correctness labels can contain parser or extraction errors, incomplete generations, and ambiguous gold answers. Item 6286 is retained as labeled and documented as ambiguous.
- Cost is a call-count proxy: one unit per strong-model call and zero per weak-model call. Measured cost and latency are not available.

### Not verified or not done

- Team and supervisor agreement that this RouteLLM-style prototype replaces the Laya-based direction is not verified.
- Vishal's Laya result and any direct comparison are not verified.
- A recorded backup demo is not done. No demo app is included.
- Results artifacts remain local because `results/` is ignored by Git; team agreement to commit them is not recorded.

For the full methodology, limitations, result table, and hand recomputation, see [`docs/document.md`](docs/document.md). For the fixed evaluation protocol and thresholds, see [`notes/prereg_2_7.md`](notes/prereg_2_7.md).
