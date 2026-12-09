# Phase 3 – Laya router (overview)

Starting fresh. Old FinQA work stays on `surya-phase3-fintech`, we don't build on it.

## The idea
A local chat assistant. Every message goes through a small router (Laya) first, which decides:
- **weak** → Qwen2.5-1.5B answers (cheap, fast)
- **strong** → Qwen2.5-7B answers (better, slower)

Goal: keep most of 7B's quality while calling it less often.

## What it covers
- general questions + finance questions (no documents, e.g. "what is EBITDA?")
- English only for v1
- everything runs locally (Ollama), no paid APIs

## Is Laya "viable"? (all 3 must pass)
1. better decisions than random AND a TF-IDF baseline
2. its scores give thresholds that hold up on new data
3. routing adds very little delay

Pass marks are in `03_evaluation.md`.

## Credit
- Current router: Laya (0.5.6).
- History: the project began as a RouteLLM-inspired prototype (RouteLLM 0.2.0, lm-sys). That phase is kept on record in `README.md` under "History". The current architecture does not use RouteLLM, and we are not reproducing their results.

## Notes in this folder
- `01_router_design.md` – how the router works
- `02_data_and_labels.md` – datasets, labelling, splits
- `03_evaluation.md` – baselines, pass marks, sanity check
- `04_app.md` – the chat app
- `06_laya_findings.md` – what we found out about Laya
- `07_datasets_found.md` – dataset research
- `interfaces.md` – formats everyone agrees on
- `laya_training_brief.md` – Vishal's Laya training task
- `next_steps.md` – what to do first + who does what
