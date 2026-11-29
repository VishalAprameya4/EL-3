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
