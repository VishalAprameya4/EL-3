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
- same system prompt as the app, roughly:
  > Answer helpfully and concisely. When the question has one definite answer, end with a line `Final answer: …`
- temperature 0, max 512 tokens, each model's own chat template

## Grading (checked on the `Final answer:` line, else last line)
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
  - near-duplicates (almost the same wording) → still to do, at the split step
- datasets with a real train split (TriviaQA, NQ-Open, GSM8K, MATH): their train questions → our train/dev, their official test (or val for TriviaQA/NQ) → our test only
- datasets that only have a test split (MMLU-Pro, FinKnow, MMLU finance subjects): we split them 70/15/15 ourselves – say so in the report
- fixed seed
- test split frozen in a commit, used **once** at the end

## Budget
- first: timing pilot, ~50 questions per group
- then ~24 h GPU total (overnight runs) → hopefully ~1000 per group
