# Four-way EEG movie matching benefits from a known one-to-one gallery

Given four pooled EEG responses and the four same-category movies, with each movie known to occur exactly once, joint matching identified 113/244 objects (46.3%, chance 25%). It assigned all four correctly in 16/61 categories. Across original and second objects it recovered 56/122 and 57/122 respectively. These are portions of the same joint assignments, so they cannot serve as independent replications.

| Comparator | Correct out of 244 | EEG joint accuracy gain, percentage points (99% interval) |
|---|---:|---:|
| Chance | 61 expected | +21.31 [9.43, 33.61] |
| Schedule with identical one-to-one constraint | 58 | +22.54 [9.43, 36.07] |
| EEG making independent choices | 87 | +10.66 [0.00, 21.72] |

EEG exceeded the tested schedule model even when it received the same four queries, movies and assignment constraint. The lower bound against independent EEG choices landed exactly at zero, missing the strict promotion rule. All 244 independent choices' correctness matched the archived scores. Permuting query and candidate order independently preserved every assignment after restoring labels. This is identification on a reused, closed gallery with ten pooled viewers. The next endpoint is the actual surface loss for these fixed choices; matching a movie does not guarantee that its edit improves the target shape.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Scorer](score.py)
