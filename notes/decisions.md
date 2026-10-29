# Decisions and recorded defaults

- Use seed 0 for the 90/10 training/validation split and calibration.
- Define `s = 1 - P(weak_correct = 1 | query)` and route strong when `s >= tau`.
- Calibrate at target strong shares 25%, 50%, and 75% with NumPy's default linear quantile method.
- Treat each strong call as one cost unit and each weak call as zero. This is a call-count proxy, not measured cost or latency.
- Use random-router seeds 0, 1, and 2; summarize the mean and min-to-max range.
- Keep the gold label for ambiguous item 6286 and document the ambiguity.
- Keep incomplete outputs and extraction failures as recorded; report them as limitations.
- `results/` is Git-ignored. Preserve generated results locally and do not force-add them without a team decision.
- No team agreement on the RouteLLM-style scope replacing the Laya direction is verified in the repository. State that as not verified.
- The user approved committing and pushing the presentation deck with the current project changes on 2026-10-30.
- For the preregistered comparison, call realized shares similar when the learned share and the random mean share at the same target differ by at most 5 percentage points.
- The pilot CSV has no `item_id` or `query_id` column. Identify the validation example by its one-based position in the deterministic validation partition and show a query excerpt.
- The GUI router is RouteLLM 0.2.0's built-in `bert` router, selected by the user. Use the installed `Controller.route()` path and default `routellm/bert_gpt4_augmented` checkpoint; do not substitute the project's correctness classifier.
- The BERT GUI uses the RouteLLM BERT score to select a Qwen destination, then calls that destination through local Ollama. Its threshold control starts at 0.50 as a UI default, not a calibrated strong-call share. The default answer tags are `qwen2.5:1.5b` and `qwen2.5:7b`.
- The user approved downloading the RouteLLM BERT checkpoint to `/private/tmp/routellm-hf-cache`; the GUI uses the cache in offline mode by default.
- The user approved materializing frozen per-item routes for the optional Streamlit replay app. It reuses the saved model outputs, makes no model/API calls, and leaves aggregate test results unchanged. It does not accept arbitrary new prompts.
