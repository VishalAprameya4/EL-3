# Chat app – UI spec (v1)

Owner: Sudeepti (workstream C). Router + labels: Pavan. Eval: Surya. Grading: Vishal.

Everything marked **(agreed)** was decided by the team. Things marked **(suggestion)** are my proposals – change them if you want, just tell the team.

---

## 1. What we're building

A ChatGPT-style chat app that runs fully on one laptop.

Every message goes through a **router** first. The router decides who answers:
- **qwen2.5:1.5b** – small, fast, cheap
- **qwen2.5:7b** – bigger, better, slower

The point of the product is to show the router saves 7B calls without hurting answer quality much. So the UI should make the routing **visible** (which model answered and why).

No internet, no API keys, no accounts. Models run in Ollama on the same machine. **(agreed)**

---

## 2. Tech stack

| thing | choice |
|---|---|
| UI | **Streamlit** (`st.chat_message`, `st.chat_input`, `st.sidebar`) **(agreed)** |
| models | Ollama HTTP API on `http://localhost:11434` **(agreed)** |
| HTTP | `requests` (already in `requirements.txt`) |
| runs at | `http://localhost:8501` in the browser – the browser is just the screen, nothing leaves the machine |
| later | wrap in a desktop window with `pywebview` if time allows **(agreed)** |

Run it with:
```bash
source .venv/bin/activate
pip install streamlit        # will be added to requirements.txt
streamlit run app/chat.py
```

### Files (suggestion)
```
app/
  chat.py          # the Streamlit page – UI only
  ollama_client.py # stream_reply(), check_ollama()
  fake_router.py   # stand-in route() until the real one lands
```
Keep the UI and the Ollama code separate so the real router can be dropped in by changing one import.

---

## 3. Layout

```
┌───────────────┬──────────────────────────────────────────────────┐
│ SIDEBAR       │  Laya Router Chat                                │
│               │                                                  │
│ ● Ollama OK   │  ┌────────────────────────────────────────────┐  │
│   1.5b ✓ 7b ✓ │  │ 🧑 What is EBITDA?                          │  │
│               │  └────────────────────────────────────────────┘  │
│ Cost vs       │  ┌────────────────────────────────────────────┐  │
│ quality       │  │ 🤖 EBITDA stands for earnings before ...    │  │
│ cheaper ── ●──│  │    Final answer: earnings before interest,  │  │
│ ── better     │  │    taxes, depreciation and amortisation     │  │
│ (50% to 7B)   │  │                                            │  │
│               │  │  qwen2.5:1.5b · score 0.23 · 140 ms         │  │
│ Session stats │  │  [ Retry with 7B ]                          │  │
│ 1.5b: 7  7b: 3│  └────────────────────────────────────────────┘  │
│               │                                                  │
│ [Clear chat]  │  ┌────────────────────────────────────────────┐  │
│               │  │ Type a message…                        ➤   │  │
│ English only  │  └────────────────────────────────────────────┘  │
└───────────────┴──────────────────────────────────────────────────┘
```

---

## 4. Components

### 4.1 Chat history
- shows every user message and assistant reply of this session, oldest at top
- assistant replies render as markdown (lists, bold, code blocks, LaTeX via `$…$` is a bonus)
- the reply **streams** in word by word **(agreed)**

### 4.2 Info line under each assistant reply (agreed)
Small grey text (`st.caption`):
```
qwen2.5:1.5b · router score 0.23 · routed in 140 ms
```
- model name exactly as returned by `route()`
- score = `p_strong_needed`, 2 decimals
- routed time = `latency_ms`, rounded to whole ms
- (suggestion) also show the model's answer time: `· answered in 2.4 s`
- extra tags when relevant:
  - `· fallback` – router failed / timed out, 7B used
  - `· router saw a shortened message` – reason `too_long`
  - `· retry` – this reply came from the Retry button

### 4.3 "Retry with 7B" button (agreed)
- only on replies that came from **1.5B**
- clicking it re-sends the **same user message** to **7B**, skipping the router
- (suggestion) the 7B reply appears **below** the 1.5B one (don't replace it), so you can compare both. Tag it `retry`.
- (suggestion) after a retry, hide the button on that reply so it can't be spammed
- each button needs a unique `key` (e.g. the message index) – Streamlit requirement

### 4.4 Message input
- `st.chat_input("Type a message…")`
- empty / whitespace-only → nothing happens **(agreed)**
- (suggestion) disable input while a reply is streaming

### 4.5 Sidebar

**Ollama status (suggestion)**
- on page load, call `GET /api/tags` and check both models are installed
- green dot "Ollama OK · 1.5b ✓ 7b ✓", or a red warning:
  - Ollama not running → "Start Ollama: `sudo systemctl start ollama`"
  - model missing → "Run `ollama pull qwen2.5:7b`"

**Cost vs quality slider (agreed)**
- `st.select_slider` with 5 stops, labels left → right: cheaper … better
- stops map to the target share of messages sent to 7B:

| stop | label | target share |
|---|---|---|
| 1 | cheapest | 0.10 |
| 2 | | 0.25 |
| 3 | balanced (default) | 0.50 |
| 4 | | 0.75 |
| 5 | best | 0.90 |

- show the meaning under it, e.g. "≈ 50% of messages go to 7B"
- the slider value is passed to `route(message, target_share)`. The UI never sees raw thresholds – the router looks them up.

**Session stats (suggestion)**
- counts of replies from 1.5B / 7B this session, and how many retries
- nice for the demo: shows routing actually saving 7B calls

**Clear chat**
- wipes `st.session_state` history. Nothing on disk to clear.

**Footer note**
- "English only · runs locally · nothing is saved"

---

## 5. What happens when a message is sent

```
user types message
      │
      ▼
route(message, target_share)          ← fake now, Laya later
      │
      ├─ reason "empty"        → do nothing
      ├─ reason "non_english"  → show fixed reply, no model call
      └─ model = 1.5b / 7b     → stream reply from Ollama
                                   │
                                   ▼
                          show reply + info line (+ Retry button if 1.5b)
```

Rule: **route first, then call the model.** Never call both models for the same message (that defeats the point), except via the Retry button.

---

## 6. Router interface (agreed – don't change without telling the team)

```python
route(message: str, target_share: float = 0.50) -> dict
```
Returns:
```python
{
  "model": "qwen2.5:1.5b" | "qwen2.5:7b" | None,   # None = don't call any model
  "p_strong_needed": float,                       # 0..1, router score
  "threshold": float,                             # cut-off used for this target_share
  "latency_ms": float,                            # time the router took
  "reason": "router" | "non_english" | "too_long" | "fallback" | "empty",
}
```

| reason | model | what the UI does |
|---|---|---|
| `router` | 1.5b or 7b | normal |
| `too_long` | 1.5b or 7b | normal + "shortened" tag |
| `fallback` | 7b | normal + "fallback" tag |
| `non_english` | None | fixed reply: *"Only English is supported in this version."* |
| `empty` | None | nothing |

### Fake router to start with
```python
# app/fake_router.py
import random
import time

def route(message: str, target_share: float = 0.50) -> dict:
    start = time.perf_counter()
    if not message.strip():
        return {"model": None, "p_strong_needed": 0.0, "threshold": 0.0,
                "latency_ms": 0.0, "reason": "empty"}
    score = random.random()
    threshold = 1 - target_share
    model = "qwen2.5:7b" if score >= threshold else "qwen2.5:1.5b"
    return {"model": model, "p_strong_needed": score, "threshold": threshold,
            "latency_ms": (time.perf_counter() - start) * 1000, "reason": "router"}
```
To test the other cases, temporarily hard-code e.g. `reason="non_english", model=None`.

The real one will be `from router import route` (or similar) with the **same** signature – swapping should be a one-line import change.

---

## 7. Calling Ollama

`POST http://localhost:11434/api/chat`

```json
{
  "model": "qwen2.5:1.5b",
  "stream": true,
  "keep_alive": "30m",
  "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 1024},
  "messages": [
    {"role": "system", "content": "<SYSTEM PROMPT>"},
    {"role": "user",   "content": "<latest user message>"}
  ]
}
```

**System prompt (agreed, frozen v2 – read it from `config/generation.json`, don't copy-paste):**
```
Answer helpfully and concisely. If the question has a single definite answer (a number, name, date or option), finish with a last line in the form `Final answer: <answer>`. For multiple-choice questions, choose exactly one option and give its letter.
```

**Options (agreed – must match labelling, don't tweak):** temperature 0, context 2048, max 1024 output tokens. Load them from `config/generation.json` (`ollama_options`) so the app can never drift from labelling.

**Streaming:** the response is one JSON object per line. Each has `message.content` (a text chunk) and `done`. Yield chunks into `st.write_stream(...)`. The last line (`done: true`) has timing info (`total_duration`, `eval_count`) if you want "answered in X s".

**Errors to handle:**
| problem | what to show |
|---|---|
| connection refused | "Ollama isn't running" |
| 404 / model not found | "Model not installed – run `ollama pull …`" |
| timeout (suggestion: 120 s) | "The model took too long, try again" |
| stopped at 1024 tokens (`done_reason: "length"`) | (suggestion) small tag "reply cut at 1024 tokens" |

`keep_alive` keeps the model in memory between messages so it doesn't reload every time.

---

## 8. Conversation memory – please read

**v1 sends only the latest message** to the model (plus the system prompt), not the whole chat history.

Why: the router only looks at the latest message, and our labels were made from single messages. If the model sees history but the router doesn't, the router's decisions won't match what it was trained on.

Side effect: follow-ups like "explain that more simply" won't know what "that" is. Known v1 limitation – multi-turn is an extension.

> ⚠️ This one was implied by our "router sees the latest message only" decision but not explicitly agreed for the model side. Confirm with Pavan before building around it.

---

## 9. State (`st.session_state`)

Suggestion:
```python
st.session_state.messages = [
  {"role": "user", "content": "What is EBITDA?"},
  {"role": "assistant", "content": "...", "model": "qwen2.5:1.5b",
   "score": 0.23, "routed_ms": 140, "answer_s": 2.4,
   "reason": "router", "is_retry": False, "retried": False,
   "user_index": 0},          # which user message this answers
]
st.session_state.target_share = 0.50
st.session_state.stats = {"qwen2.5:1.5b": 0, "qwen2.5:7b": 0, "retries": 0}
```
Streamlit re-runs the whole script on every click, so everything must come from `session_state`.

---

## 10. Privacy (agreed)

- nothing written to disk – no logs of messages or answers
- history lives in `session_state` only and is gone when the tab closes / "Clear chat"
- no analytics, no external calls (Streamlit's own usage stats: turn off with `gatherUsageStats = false` in `.streamlit/config.toml`)

---

## 11. Hardware notes

- **Dev laptop (6 GB GPU):** 7B runs on GPU, 1.5B mostly on CPU → 1.5B replies will feel slow. That's expected.
- **Demo machine (8 GB GPU):** both models should fit on the GPU – still to be tested there.
- Ollama on any machine running the app needs:
  ```
  OLLAMA_FLASH_ATTENTION=1
  OLLAMA_KV_CACHE_TYPE=q8_0
  ```
  (set in `/etc/systemd/system/ollama.service.d/override.conf`, see `run_log.md`)
- First message after starting can take 5–15 s while a model loads. (suggestion) show "Loading model…" spinner.

---

## 12. Done when (checklist)

- [ ] app starts with `streamlit run app/chat.py`
- [ ] sidebar shows Ollama status correctly (try with Ollama stopped)
- [ ] a message gets routed (fake router), streams a reply from the chosen model
- [ ] info line shows model, score, routed time
- [ ] Retry with 7B works and only appears on 1.5B replies
- [ ] slider changes how often 7B gets picked (with the fake router you'll see ~10% vs ~90%)
- [ ] empty message does nothing; `non_english` shows the fixed reply with no model call
- [ ] `fallback` / `too_long` tags show up (hard-code to test)
- [ ] Clear chat empties everything
- [ ] nothing is written to disk
- [ ] swapping fake → real router is a one-line import change

---

## 13. Not in v1

- chat history / memory sent to the model (see §8)
- saving or exporting chats
- file / document upload
- other languages
- user accounts, login
- choosing the model manually (other than Retry)
- the desktop window wrapper – last step, only if time

---

## 14. Still open

- visual style, colours, title, icon → Sudeepti decides
- real thresholds file → comes from Pavan after calibration (format: `{"0.10": …, "0.50": …}` in `interfaces.md`)
- real language detection → inside the real `route()`, the UI just reacts to `reason`
- §8 memory decision → confirm with Pavan
- where the app file lives / name → `app/chat.py` suggested
