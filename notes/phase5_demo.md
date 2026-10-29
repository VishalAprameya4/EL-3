# Phase 5: Streamlit replay demo

## Behavior

`app/demo.py` replays the 200 GSM8K test questions with their saved weak/strong parsed answers and frozen per-item router decisions. The visible notice is **“Replay of precomputed outputs. No models run in this app.”** The selected route's saved answer, correctness, gold answer, and both model outputs are available in the interface. It does not accept arbitrary prompts, load an LLM, or call an external API.

The per-item decisions were materialized after explicit user approval by running the frozen training-only classifier and thresholds over the test questions. This second pass used no test labels for model fitting, threshold selection, or tuning and did not rewrite the held-out aggregate results. Existing model generations in `data/weak_test.jsonl` and `data/strong_test.jsonl` were reused.

## Shared summary and verification

The app imports `score_routes()` from `src/evaluation_metrics.py`; the evaluator also uses this function. All 14 learned, random-seed, always-weak, and always-strong aggregate rows supported by the app were checked against `results/cost_quality.csv` and matched exactly. The evaluator's aggregate metrics were not regenerated or changed.

The separate output `results/demo_predictions.json` is Git-ignored with the other results. The app reports a visible match or mismatch against `results/cost_quality.csv` at runtime.

## Environment and launch

- Streamlit: `1.66.1`, installed only in `.venv-demo/`.
- Dependency pin: `requirements-demo.txt`.
- Launch: `.venv-demo/bin/streamlit run app/demo.py --server.headless true --server.port 8501`
- Verified URL: `http://127.0.0.1:8501` (HTTP 200).
- The initial view showed item 1 routed to `Qwen2.5-7B-Instruct`, precomputed answer `70000.0`, marked correct; summary: 39.5% strong-call share and 83.0% accuracy, matching the CSV.
