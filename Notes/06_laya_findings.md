# What we found about Laya

From the model card, docs and two papers. **Not double-checked yet** – verify before putting anything on slides.

## Basics
- "decision model": takes a state + typed questions, gives answers with probabilities. Doesn't generate text.
- English `laya`: ModernBERT-large + small decision head, ~421M, Apache-2.0
- question types: `choice`, `score`, `noul` (yes/no)
- several questions in one forward pass works

## Limits / gotchas
- English checkpoint: 512 tokens total, ~192 go to the question → ~320 left for the input
- multilingual: 1024 default, can go to 8192
- probabilities are over-confident → need temperature fitting
- `noul` can follow option wording instead of the input (issue #156) → use 2-option choice
- answers flip when option order changes (~26–30%). Shuffling in training cuts it to ~7%.
- fine-tuning can stall depending on seed (issue #963)
- English checkpoint breaks on non-English text
- Vega / `vegaml-learn` parts are non-commercial licensed → avoid

## Routing evidence so far
- one paper (arXiv 2610.02267) found Laya **zero-shot** routing ≈ chance
- nobody has tried fine-tuned Laya on correctness routing → that's our part

## Speed (author numbers, T4 GPU)
- ~40 ms for one question
- CPU: few hundred ms → need to measure on our laptop

## Links
- https://huggingface.co/convaiinnovations/laya
- https://github.com/NandhaKishorM/laya
- https://nandhakishorm.github.io/laya/finetune/
- https://arxiv.org/abs/2610.02267
- https://arxiv.org/abs/2611.09803

Installed right now: laya 0.4.9 (we'll move to 0.5.6)
