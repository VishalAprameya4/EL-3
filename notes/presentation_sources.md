# Presentation sources

Every slide footer credits RouteLLM (lm-sys) as the framework source. Speaker notes include source details. The deck is a scaled-down reimplementation, not a reproduction of RouteLLM results.

| Slide | Content | Source files and references |
|---:|---|---|
| 1 | Title, presenter name and date, and prototype framing | User's presentation brief; project context for presenter name; current presentation date; `README.md`; [lm-sys RouteLLM](https://github.com/lm-sys/RouteLLM). |
| 2 | Why route requests | Project framing in `CLAUDE.md`; RouteLLM framework summary at [lm-sys RouteLLM](https://github.com/lm-sys/RouteLLM). |
| 3 | RouteLLM framework, preference data, BERT router | Official [RouteLLM README](https://github.com/lm-sys/RouteLLM#routers); installed `routellm` 0.2.0 source `~/routellm-clone/.venv/lib/python3.14/site-packages/routellm/routers/routers.py`, lines 106–130. The upstream README supports the preference-data claim; the installed code confirms the sequence-classifier implementation and score calculation. |
| 4 | Correctness labels and TF-IDF logistic regression | `src/router_correctness.py`; `notes/phase3_router.md`; `src/answer_parsers.py`; installed `routers.py`, lines 106–130. |
| 5 | Pilot setup and data sizes | `notes/phase2_pipeline.md`; `notes/phase3_router.md`; `results/phase3_thresholds.json`; verified split counts for `data/routing_pilot.csv`. |
| 6 | Cost-quality plot and outcome | `results/cost_quality.png`; `results/cost_quality_caption.txt`; `results/cost_quality.csv`; `results/test_summary.json`; `notes/prereg_2_7.md`. |
| 7 | Test results table with learned, random, always-weak, and always-strong baselines; gaps | `results/cost_quality.csv`; `results/test_summary.json`; comparison rules in `notes/prereg_2_7.md`. |
| 8 | Limitations including parser assumptions and next steps | `docs/document.md`; `notes/phase2_pipeline.md`; `notes/phase3_router.md`; `notes/phase4_checks.md`; `results/phase3_validation_checks.json`. |

## Verification notes

- The RouteLLM BERT class in the installed package is at `routers/routers.py:106–130`. It tokenizes a prompt, calls a three-label sequence classifier, applies softmax, sums the probabilities for labels 1 and 2, and returns `1 - binary_prob`. The source does not establish the semantic meaning of those labels.
- The result plot is embedded from the requested PNG. The table on slide 7 is a native PowerPoint table.
- Slide render previews were inspected at full size. Finalizer checks found 8 slides, one native table on slide 7, no overflow findings, and a passing package/import check. Native rendering in PowerPoint was not separately verified.
- The revised deck adds the presenter/date, always-weak and always-strong results to the slide 7 table, and parser assumptions to slide 8. The revised PPTX was imported, rendered, inspected at full size, and finalized with zero layout or package-integrity findings.
