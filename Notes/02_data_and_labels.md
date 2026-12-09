# Data + labels

## Datasets (4 groups, roughly balanced)
| group | datasets |
|---|---|
| short facts | TriviaQA, NQ-Open |
| maths | GSM8K, MATH |
| general knowledge | MMLU-Pro (minus business/econ) |
| finance | BizBench FinKnow, MMLU-Pro business + econ, MMLU accounting/econ subjects |

- no non-commercial (NC) licensed sets → dropped FinEval CFA-Easy
- known gap: MCQ questions come with options, real users don't type like that. Put it in limitations.
- open to swapping in better datasets if we find them

## Labelling
- we run **both models ourselves** (not reusing leaderboard results – those were scored by option likelihood, not by actually writing an answer)
- leaderboard results only as a cross-check
- same system prompt as the app – **frozen v2 in `config/generation.json`** (see trials below)
- temperature 0, max 1024 tokens, context 2048, each model's own chat template

### Prompt trial v1 (2026-11-29, 10 train-side/recorded questions)
- 1.5B skipped `Final answer:` on 5/10 (treated it as optional), 7B on 3/10
- MATH: both used `\boxed{}` instead – fine, grader reads it
- 3/20 replies cut at 512 tokens (hard maths/science)
- MCQ mess: "3.89 eV" with no letter, "B and F", "C … Final answer: B is also correct"
- decided: try a clearer prompt (v2), raise max tokens **512 → 1024**

### Prompt trial v2 (same 10 questions, max 1024 tokens)
> Answer helpfully and concisely. If the question has a single definite answer (a number, name, date or option), finish with a last line in the form `Final answer: <answer>`. For multiple-choice questions, choose exactly one option and give its letter.
- no replies cut off any more (the matrix question needed ~850–970 tokens, both models then got it right)
- 7B: `Final answer:` 8/10 (other 2 used `\boxed{}`), always one letter for MCQ now
- 1.5B still skips the line sometimes on short answers ("Foals") → grader falls back to last line, fine
- answers got terser: "2007" instead of "June 29, 2007" → strict NQ matching marks it wrong. Grading noise, not a prompt bug.
- 7B flipped Xenon → Krypton just from the prompt change. Labels depend on the exact prompt → that's why app + labelling must use the same one.
- 7B worst case 247 s for one question (throttled GPU)

## Grading (checked on the `Final answer:` line, else last line)
- answer order to look in: `Final answer:` line → last `\boxed{}` → last line
- MCQ: counts only if the final answer names **exactly one** option letter ("B and F" = wrong). No letter but text exactly matching one option = OK.
- numbers: strip `$ , %`, compare as numbers. GSM8K exact, MATH uses standard equivalence
- MCQ: letter matches (or exact option text)
- TriviaQA / NQ: normalise, answer contains one of the gold aliases
- **hand-check 100 graded train answers** before freezing the rules
- code: `scripts/generate_answers.py` (runs both models, saves raw replies, resumable) → `scripts/grade_answers.py` (grader `g1`, seconds to re-run) → `data/labels/graded.jsonl`
- tests: `python tests/test_grading.py` – 39 cases from what we actually saw ("B and F", "3.89 eV", `\boxed`, "I think…")
- checked on the 20 prompt-trial v2 answers: all graded as a human would, except the open question below
- for Vishal:
  - [ ] hand check: `python scripts/grade_answers.py --handcheck 100` → `data/labels/handcheck.csv` (train-side only), fill `human_says`, fix rules where they disagree, bump `GRADER_VERSION`
  - [ ] decide: "2007" vs gold "June 29, 2007" (and "53" vs "about 53 years old") – keep strict, or accept when the gold contains the answer?
  - [ ] later: hand-grade 50 WildChat sanity answers

## Splits
- pool everything, 70 / 15 / 15 (train / dev / test)
- stratify by group + label
- remove duplicates / near-duplicates first
  - done in `scripts/build_pool.py`: dedupe by **question text ignoring MCQ options** (MMLU-Pro reuses MMLU / MATH / TriviaQA questions with new options, and FinKnow overlaps MMLU). Keep one copy: test-side > ours > train-side.
  - pool after dedupe: 211,263 questions (facts 177,534 · maths 21,208 · knowledge 9,816 · finance 2,705)
  - near-duplicates (almost the same wording) → done in `scripts/make_sample.py`, on the labelling sample only (not the whole pool):
    - TF-IDF char 5-grams, MCQ options + LaTeX command names removed, cut-off **0.85**
    - twins aren't deleted, they're grouped into a cluster and the whole cluster goes into ONE split
    - only exception: twin of an official-test question → the non-test copy is dropped (test can't move)
    - first try without LaTeX stripping flagged unrelated MATH precalculus questions (all full of `\begin{pmatrix}`) → fixed
    - sample (seed 0, 1500/group): 52 twin pairs, 75 questions in clusters, 3 dropped. Mostly templates ("for matrix A = … determinant", truth-table questions), a few typo copies.
    - known: short NQ questions sharing a title can score just over 0.85 ("Where was Robin Hood Prince of Thieves made?" vs "Who played Much in …") → 1 harmless drop
- order: sample now → label → split. Split happens **after** labelling because we stratify by label.
- sample file has `allowed` (splits a question may go to), `cluster_id`, and `order` (labelling order: groups take turns, so stopping early still gives a balanced set)
- datasets with a real train split (TriviaQA, NQ-Open, GSM8K, MATH): their train questions → our train/dev, their official test (or val for TriviaQA/NQ) → our test only
- datasets that only have a test split (MMLU-Pro, FinKnow, MMLU finance subjects): we split them 70/15/15 ourselves – say so in the report
- fixed seed
- test split frozen in a commit, used **once** at the end
- **done 2026-12-01:** `scripts/make_split.py` → `data/labels/splits.json` (frozen: item_id → split) + `data/labels/labels.jsonl` (for Vishal)
  - train 4,193 / dev 904 / test 900 (69.9 / 15.1 / 15.0 %), every group 70/15/15
  - strong_needed: train 34.2%, dev 34.3%, test 35.2%. Within a group the splits match to ±0.2 points, except facts test (21.0% against 18.1%) and maths test (53.6% against 52.5%): those are the official test questions, which we can't move
  - checked by the script: twin clusters in one split, every question in an allowed split, prompt-trial items not in test, re-running gives the identical file
  - after re-grading: just re-run `make_split.py`. It reuses `splits.json`, so no question moves; only labels update

## Full labelling result (2026-12-01, grader g1, all 5,997)
| group | 1.5B right | 7B right | strong_needed |
|---|---|---|---|
| facts | 26% | 39% | 19% |
| maths | 28% | 77% | 53% |
| knowledge | 25% | 51% | 34% |
| finance | 43% | 69% | 33% |
| ALL | 30% | 59% | 34% |
- 1,680 questions answered on the Mac M5 Pro (2026-11-30 17:14–18:56 UTC; rows wrongly say `laptop-rtx3050` because `--where` wasn't passed), the rest on the laptop. Results the same on both (Mac 31/59/34%, laptop 30/59/35%).
- 1.5B GSM8K only 25%: it often answers without working ("concisely"), sometimes loops until cut off. Real behaviour, not grading.
- 102 / 11,994 replies cut at 1,024 tokens.

## Pool spot check (2026-11-29, 3 random per source)
- conversion looks right everywhere: messages read OK, option letters line up, `\boxed{}` / `####` answers extracted fine
- things for grading (Vishal):
  - some NQ answers have extra words ("about 53 years old") → "answer contains alias" fails if the model just says "53"
  - TriviaQA aliases have junk like "Red and White (disambiguation)" – harmless
  - MATH answers like `(2,3)`, `\sqrt{10}` need proper maths-equivalence, not string match
- dataset noise: MMLU-Pro has some broken/wrong items (e.g. a stroke/face-recognition question with gold "cerebellum", a physics MCQ whose options only answer half the question). Known issue with MMLU-Pro. Effect: both models "wrong" → label = weak is enough. Mention in limitations.

## Items used for prompt testing → must NOT go into test
`mmlu_pro-test-09820`, `mmlu_pro-test-04443`, `finknow-test-0189`, `mmlu_pro-test-07535`
(the other 6 trial items were train-side, so they can't reach test anyway)

## Budget
- first: timing pilot, ~50 questions per group
- then ~24 h GPU total (overnight runs) → hopefully ~1000 per group

### Timing test (2026-11-29, after reboot, first 200 of the labelling order)
- GPU back to normal: 7B **33.6 tok/s**, 1.5B 34 tok/s (was 3.5 tok/s while throttled)
- 200 questions × 2 models = 22 min → ~6.5 s per question → **whole sample (5,997) ≈ 11 h**, one overnight run. No need to cut the sample.
- graded (`g1`): 1.5B right 36%, 7B right 56%, **strong_needed 28%**
  - facts 14 / 26 / 18%, maths 42 / 74 / 36%, knowledge 32 / 56 / 36%, finance 56 / 68 / 22%
  - NQ is very hard for both (1/24 right, real wrong answers, not grading) → mostly "both wrong" → weak
  - 1.5B GSM8K 54% – probably "concisely" makes it skip reasoning. Real product behaviour, fine as a label.
- overnight run 1 (2026-11-29/30): stopped with 1,354 questions done. Ollama was **OOM-killed** (9.1 GB RAM + 4.9 GB swap). Likely cause: llama.cpp's prompt cache in RAM (log showed 8,098 of 8,192 MiB just before). `LLAMA_ARG_CACHE_RAM=0` should turn it off, but that's **untested, and not set on the laptop** (checked 2026-11-30). `generate_answers.py` now retries if Ollama drops the connection (not tested on a real crash).
- run 2 (laptop, 2026-11-30 19:08-22:07 IST): now 2,534 questions with both answers, 3,463 to go. Normal speed (7B 34 tok/s).
- re-running gives a different reply sometimes even on the same laptop (1 of 6 in a small test, and it changed right -> wrong; cause not known). Measure it before mixing machines.
- rows made with `--workers` > 1 include queue wait in `seconds` -> don't use them for speed numbers.
- known prompt quirk, **kept v2 on purpose** (2/26 TriviaQA): 7B sometimes answers non-MCQ trivia with a letter ("Final answer: S." for Socrates, "B" with no options) because of the "give its letter" sentence. Minor, goes in limitations.
