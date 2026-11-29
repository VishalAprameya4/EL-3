# Interfaces (agreed formats)

Don't change these without telling the team. Everyone builds against them.
(who: Pavan = data/route(), Vishal = grading + Laya training, Sudeepti = app, Surya = eval)

## 1. Labels file (one row per question)
```
item_id, group, source, split, message,
weak_answer, strong_answer,
weak_correct, strong_correct, strong_needed
```
- `group`: facts / maths / knowledge / finance
- `split`: train / dev / test
- `*_correct`, `strong_needed`: 0 or 1

Made by: Pavan (answers + split) and Vishal (grading)
Used by: Vishal (Laya training), Surya (eval)

## 2. Router function
```python
route(message, target_share=0.50) -> {   # target_share = slider value (0.10 … 0.90)
    "model": "qwen2.5:1.5b" | "qwen2.5:7b" | None,
    "p_strong_needed": float,
    "threshold": float,
    "latency_ms": float,
    "reason": "router" | "non_english" | "too_long" | "fallback" | "empty",
}
```
Made by: Pavan (uses Vishal's checkpoint + thresholds)
Used by: Sudeepti (app), Surya (eval)
(Sudeepti can start with a fake `route()` that returns fixed values)

## 3. Thresholds file (JSON)
```json
{ "0.10": 0.83, "0.25": 0.71, "0.50": 0.52, "0.75": 0.33, "0.90": 0.18 }
```
target strong share → threshold. Numbers above are made up, just the shape.

Made by: Vishal (calibration on dev)
Used by: `route()`, Sudeepti (slider), Surya (eval)
