# Dataset research

Rough notes from the search. Counts/licences mostly from HF pages – recheck when downloading.

## Already-recorded results for our models
- **Open LLM Leaderboard** (HF) has per-question results for Qwen2.5-1.5B-Instruct and 7B-Instruct: MMLU-Pro, BBH, GPQA, MATH-hard, IFEval, MuSR. Needs HF login.
- **RouterEval** repackages the same thing.
- catch: most were scored by option likelihood, not by writing an answer → only a cross-check for us
- RouterBench, SPROUT, EmbedLLM, RouteLLM data → no Qwen2.5, not useful

## General (checkable answers)
- TriviaQA, NQ-Open – short natural questions, closest to real chat
- GSM8K, MATH – maths
- MMLU / MMLU-Pro – MCQ (MIT)
- ARC, HellaSwag – skipped, don't look like chat

## Finance, no documents
- BizBench FinKnow – 744 CFA-style MCQ, Apache-2.0 ✅
- MMLU-Pro business (789) + economics (844) ✅
- MMLU accounting / econ subjects ✅
- FinEval CFA-Easy – NC licence ❌
- FinanceBench – needs documents ❌
- finance-alpaca – no gold answers ❌ (maybe useful as example queries)
- Chinese FinEval – not English ❌

## Real chat (for the sanity check)
- **WildChat** – ~1M real ChatGPT chats, ODC-BY, no login ✅ (picked)
- Arena-140k – CC-BY, but more "trick" prompts
- lmsys-chat-1m – gated
