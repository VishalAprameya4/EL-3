# Evaluation

## Compare against
- random routing
- TF-IDF + logistic regression
- always weak / always strong
- oracle (perfect router, upper bound)

## Pass marks (commit these BEFORE the test run)
- **(a) decisions** – at 25 / 50 / 75 % strong share, Laya beats random AND TF-IDF on test accuracy. Bootstrap 95% range of the gain must be above 0.
- **(b) calibration** – realised strong share on test within ±5 points of the target
- **(c) overhead** – Laya median decision time ≤ 10% of the 1.5B model's median answer time

## Real-chat sanity check
Not for training. Only run once, during evaluation.
- ~200 English single messages from **WildChat** (real user chats, ODC-BY licence, no PII)
- both models answer each one
- **pairwise judging**: judge sees both answers, says which is better or tie. Done twice with order swapped, only count it if both agree.
- judges: **Claude** (main) + **llama3.1:8b** (second, anyone can re-run). Save every verdict + exact model id + prompt.
- Vishal hand-grades 50 to see if the judges agree with a human
- "weak good enough" = weak answer tie or better

## Other things to report
- option-order flip test (from router design)
- all 3 seed loss curves
- limitations (MCQ format, English only, one model pair)
