# Phase 2.7 preregistration

## Frozen code

- Freeze commit: `80c041a` — `Phase 3: correctness router trained on training split only`.
- Router checksum (SHA-256): `91428055c1ef0b24af12ae726acd17c5942c779580a55a3e91097f44551df947` (`src/router_correctness.py`).
- Parser checksum (SHA-256): `c66c5b6266e258432dd53230816fd9f395ebf4930e60277b78891554672555e3` (`src/answer_parsers.py`).
- Threshold checksum (SHA-256): `dc5c3d772ea8f98ca2ef9106e20d059a9fd4fee7d38971bf561d0e5510cefe22` (`results/phase3_thresholds.json`).

## Frozen thresholds

| Target strong share | Threshold `tau` | Validation calls |
|---:|---:|---:|
| 25% | 0.2786663580423955 | 8 / 30 |
| 50% | 0.24489202134434612 | 15 / 30 |
| 75% | 0.22884181216631289 | 22 / 30 |

The routing score is `s = 1 - P(weak_correct = 1 | query)`. Route strong when `s >= tau`. Thresholds use NumPy's default linear quantile method on validation scores only.

## Evaluation rules fixed before test evaluation

- Target shares: 25%, 50%, and 75%.
- Random baseline seeds: 0, 1, and 2. Summarize its mean and min-to-max range.
- Learned-router accuracy uses `strong_correct` when routed strong and `weak_correct` when routed weak.
- Always-weak and always-strong are reference baselines.
- The oracle routes strong on weak-wrong/strong-right items up to the target count. It is an upper bound, not a router.
- Cost proxy: one unit per strong call, zero per weak call. Report realized strong-call share; this is not measured cost or latency.
- Compare the learned router with the random mean for the same target share. Call the realized shares similar only when their absolute difference is at most 5 percentage points; report the share difference and numeric accuracy gap at every target share.
- Keep ambiguous gold item 6286 as labeled and document its ambiguity. Keep incomplete outputs and extraction failures as recorded, and report them as limitations.

**Test results will be reported as computed; no changes to the router, thresholds, or parser after this point.**
