# EL-3: RouteLLM-Style Router Prototype

This repository contains a scaled-down router prototype inspired by the RouteLLM architecture and framework from [lm-sys](https://github.com/lm-sys/RouteLLM). RouteLLM is credited as the source of the framework. This project is a correctness-label reimplementation for a small GSM8K pilot; it is **not** a reproduction of RouteLLM's published results.

## Prototype status

### Done

- Prepared and checked GSM8K and ARC-Challenge parsing and data-loading code.
- Built the local GSM8K pilot with **300 training rows** and **200 held-out test rows**. Model outputs use Qwen2.5-1.5B-Instruct as weak and Qwen2.5-7B-Instruct as strong, with greedy decoding and the same parser.
- Fit a TF-IDF plus logistic-regression classifier on 270 training rows, calibrated thresholds on 30 validation rows, and froze the router and parser before test evaluation.
- Ran the preregistered held-out evaluation once. At target strong-call shares of 25%, 50%, and 75%, the learned router's realized shares were 39.5%, 60.0%, and 70.0%. It beat the random mean at a similar realized share only at the 75% target, by **1.33 percentage points**. The other target comparisons had larger realized-share differences.
- The local GUI calls RouteLLM 0.2.0's built-in BERT router through `Controller.route()`, then runs the selected Qwen2.5 answer model locally through Ollama. The BERT router uses RouteLLM's default preference-trained checkpoint, not this project's correctness classifier. The local Qwen2.5-1.5B and Qwen2.5-7B Ollama models map to the weak and strong destinations. A sample question routed to strong and returned “19 muffins left.” See `notes/phase5_gui.md` for launch details.
- A separate Streamlit replay app at `app/demo.py` displays saved answers for the 200 pilot test questions together with the frozen routing choices. It does not run models, accept arbitrary prompts, or call external APIs. Streamlit 1.66.1 is isolated in `.venv-demo/`; launch with `.venv-demo/bin/streamlit run app/demo.py --server.headless true --server.port 8501`. The initial screen showed a precomputed answer and a summary matching `results/cost_quality.csv`.
- Prepared a new 20-row training-only hand-check review in `notes/phase2_handcheck_review.md`. User review and any correction decision remain pending.
- Recorded the evaluation in `docs/document.md`, `notes/phase4_checks.md`, and the local `results/` artifacts. The results directory is Git-ignored.

### Simplifications and limitations

- RouteLLM's learned routers use preference data; this prototype predicts whether the weak model's GSM8K answer will be correct. The [lm-sys RouteLLM README](https://github.com/lm-sys/RouteLLM#routers) describes the reference routers. The installed `routellm` 0.2.0 BERT classifier is implemented in `routellm/routers/routers.py` lines 106–130.
- The router is TF-IDF plus logistic regression, a simplified alternative to RouteLLM's BERT router.
- The validation set has 30 rows and the test set has 200. Validation AUROC was 0.4943; validation accuracy was 0.7333, equal to the always-weak majority baseline.
- The evaluation covers one GSM8K pilot and one weak/strong model pair. Correctness labels can contain parser or extraction errors, incomplete generations, and ambiguous gold answers. Item 6286 is retained as labeled and documented as ambiguous.
- Cost is a call-count proxy: one unit per strong-model call and zero per weak-model call. Measured cost and latency are not available.

### Not verified or not done

- Team and supervisor agreement that this RouteLLM-style prototype replaces the Laya-based direction is not verified.
- The RouteLLM BERT GUI generates a local answer from the routed Qwen model. The separate Streamlit app remains a replay of precomputed pilot answers and does not answer arbitrary new prompts.
- The frozen per-item routes for the replay app were materialized after user approval. Aggregate evaluation files were not rewritten; details are in `notes/phase5_demo.md`.
- Vishal's Laya result and any direct comparison are not verified.
- A recorded backup demo is not done.
- Results artifacts remain local because `results/` is ignored by Git; team agreement to commit them is not recorded.

For the full methodology, limitations, result table, and hand recomputation, see [`docs/document.md`](docs/document.md). For the fixed evaluation protocol and thresholds, see [`notes/prereg_2_7.md`](notes/prereg_2_7.md).
