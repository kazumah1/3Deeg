# Training on surface cost improved on nearest-movie selection, with uncertain gain over the category average

In each held-category fold, the true stimulus movie and silhouette measurements informed a choice among three training meshes or their aligned average. The model retained the average in 906 of 1,220 target/support configurations. These configurations reuse 305 objects in 61 categories. The same three meshes served both sibling targets in each pair.

| Comparator | Lower mean error with the movie-driven selector (99% category interval) |
|---|---:|
| Always return the category average | 1.37% [−5.20, 7.06] |
| Exchange the two siblings' movie decisions | 9.47% [0.26, 20.43] |
| Fit selection using support geometry alone | 1.37% [−5.20, 7.06] |
| Always choose the closest movie embedding | 25.67% [17.44, 33.37] |

The evaluator could reduce error by 35.72% [28.25, 42.93] by choosing the best available action on the grading points. That upper bound uses privileged target geometry. Training on surface error and permitting the average helped relative to compulsory nearest-movie retrieval. Exchanging movie decisions worsened error, which supports some object-specific targeting. The stronger average comparison remained uncertain and the locked joint criterion was missed. Keep the average as the reference and do not promote this selector to EEG. There was no tuning after scoring. Every baseline loss reproduced the existing development ledger.

[Locked protocol](PROTOCOL.md) · [Numerical summary](results.json) · [Per-target and donor scores](costs.csv)
