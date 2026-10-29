# Phase 2.7 held-out evaluation checks

The frozen evaluator ran once on 200 test items. Strong calls are a call-count proxy: one unit per strong call and zero per weak call. A learned and random comparison is called similar only when their realized shares at the same target are within 5 percentage points.

## Results by target share

| Target strong share | Learned realized share | Learned accuracy | Random mean realized share | Random mean accuracy | Accuracy gap | Share difference | Comparable? | Beats random at similar share? |
|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 25% | 39.5% | 83.0% | 23.0% | 76.3% | +6.67 pp | +16.50 pp | No | No |
| 50% | 60.0% | 87.0% | 47.5% | 81.3% | +5.67 pp | +12.50 pp | No | No |
| 75% | 70.0% | 87.5% | 72.3% | 86.2% | +1.33 pp | −2.33 pp | Yes | Yes |

The learned router beats random at a comparable realized share only at the 75% target, by 1.33 percentage points. At 25% and 50%, the learned router has higher accuracy than the random mean but also sends substantially more questions to the strong model, so those comparisons are not at similar realized shares.

## Hand recomputation: learned router at the 50% target

The frozen threshold was `tau = 0.24489202134434612`; route strong when `s >= tau`, where `s = 1 - P(weak_correct = 1 | query)`. Applying that frozen decision to the 200 raw test rows selected 120 strong calls (60.0%). Among those calls, 113 were correct according to `strong_correct`. The other 80 rows used the weak model, with 61 correct according to `weak_correct`.

`113 + 61 = 174` correct routed answers; `174 / 200 = 0.870`, matching the CSV and JSON learned-router 50% row (accuracy 87.0%, realized share 60.0%).

## Baselines and upper bound

- Always weak: 0% strong calls, 72.0% accuracy.
- Always strong: 100% strong calls, 92.5% accuracy.
- Oracle upper bound: 23.5% realized strong calls, 95.5% accuracy at all target settings. The pilot has fewer weak-wrong/strong-right rescue items than the requested strong-call counts at these targets; the oracle is an upper bound, not a router.
- The CSV and JSON contain 17 corresponding rows and match field by field. The plot shows the same rows aggregated as requested: the random mean with the min-to-max band across three seeds.
