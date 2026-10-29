# Phase 5: RouteLLM BERT router GUI

## Decision

The selected router is RouteLLM 0.2.0's built-in `bert` router. The earlier GUI based on this project's TF-IDF/logistic-regression correctness classifier was the wrong behavior and has been replaced.

The GUI calls the installed package's `Controller.route(prompt, router="bert", threshold=...)`. `Controller` uses its native `BERTRouter`, which loads the default `routellm/bert_gpt4_augmented` checkpoint, tokenizes the prompt, computes the three-label classifier score, and routes strong when the score is greater than or equal to the supplied threshold. The app defaults the threshold control to 0.50; this is a UI starting value, not a calibrated target-call-share threshold.

The destination pair defaults to the project's Qwen2.5-1.5B-Instruct weak model and Qwen2.5-7B-Instruct strong model. `Controller.route()` selects one destination; the GUI then uses a local Ollama model to generate and show the answer. The default Ollama tags are `qwen2.5:1.5b` for weak and `qwen2.5:7b` for strong. The displayed destination labels and answer-model tags can be changed with command-line options.

The GUI uses the RouteLLM package implementation and its default preference-trained checkpoint. This differs from the correctness classifier and evaluation in this project. Do not report the GUI as evaluating or improving the correctness router.

## Checkpoint/runtime state

The default BERT checkpoint was not present in the local Hugging Face cache. After the user approved downloading it, it was downloaded to `/private/tmp/routellm-hf-cache`; the model weights and tokenizer loaded successfully. The GUI starts in Hugging Face offline mode by default and does not silently download the checkpoint. A local checkpoint can instead be supplied with `--checkpoint`.

The answer panel calls Ollama at `http://127.0.0.1:11434/api/generate` with the model mapped to the selected destination. It uses deterministic decoding (`temperature=0`), saves no prompt or answer, and never calls a cloud API. Default Ollama tags are `qwen2.5:1.5b` and `qwen2.5:7b`.

The user approved downloading both answer models; both are now installed. The updated GUI is running at `http://127.0.0.1:8000`:

```bash
HF_HOME=/private/tmp/routellm-hf-cache ~/routellm-clone/.venv/bin/python src/router_gui.py
```

## Files

- `src/router_gui.py` uses `Controller.route()` from the installed `routellm` 0.2.0 package and serves the local interface.
- `gui/index.html` exposes the prompt and threshold and displays the selected destination and generated answer.
- `README.md` and `docs/document.md` describe the distinction between the RouteLLM BERT demo and the project correctness evaluation.

End-to-end verification with “A baker has 3 trays with 8 muffins each and sells 5. How many muffins are left?” at threshold 0.50 selected `Qwen2.5-7B-Instruct`, generated with Ollama tag `qwen2.5:7b`, and displayed an answer concluding “the baker has 19 muffins left.” A local weak-model smoke prompt (“What is 2 + 2?”) returned “2 + 2 equals 4.”
