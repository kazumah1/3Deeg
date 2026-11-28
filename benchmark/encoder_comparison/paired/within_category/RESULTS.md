# Training on within-category differences missed the paired decision criterion

With five fitting objects per category, subtracting the category means from EEG features and movie targets directs the regression toward variation among those five objects. The unseen target pair is scored exactly as before.

| Panel | Correct pairs, centered / ordinary temporal / pooled reference | Centered surface-error reduction vs ordinary temporal, 99% interval | Vs pooled reference |
|---|---|---:|---:|
| Original | 30 / 32 / 42 of 61 | −0.10% [−1.82, +1.46] | −1.31% [−3.08, −0.26] |
| Second | 32 / 31 / 40 of 61 | −1.45% [−7.84, +2.83] | −2.48% [−8.69, +0.27] |

Both direct comparisons with ordinary temporal training were uncertain. The extra correct pair on the second panel did not reduce average shape error. The centered readout also missed the unchanged-surface comparison on both panels. The result gives no evidence that explicit removal of training-category means rescues this compact encoder. Each category had only five distinct fitting objects; generalization to a larger within-category training set is untested.

[Locked protocol](PROTOCOL.md) · [Predictions](predictions.csv) · [All controls](results.json) · [Direct training comparison](versus-temporal.json)
