# Chat app

## Form
- **Streamlit** first – runs locally on `localhost`, the browser is just the screen, nothing goes online
- why: built-in chat + streaming, quickest to build
- at the end (if time): wrap in a desktop window with `pywebview`, same code

## Flow
message → `route()` → picked Qwen model in Ollama → reply streams back

## What the user sees
- each reply shows: which model, router score, routing time
- **"Retry with 7B"** button on 1.5B replies
- slider "cheaper ↔ better" that snaps to the pre-calibrated thresholds (default ≈ 50%)

## Privacy
- nothing saved by default, only kept for the current session

## Edge cases
- non-English → fixed reply ("only English is supported for now"), no model runs
- too long for Laya → keep start + end, drop middle
- Laya error or > 2 s → send to 7B
- empty message → don't send
- log the reason for each of these in the session
