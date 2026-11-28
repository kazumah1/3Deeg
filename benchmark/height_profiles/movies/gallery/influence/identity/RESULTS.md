# Correct movie identity made the paired shape edit useful on both panels

Keep the starting surface, the two supplied movies and the EEG-derived edit magnitude fixed. Use the recorded identity to give each target the edit associated with its own movie. This isolates the surface cost of assigning the pair at that magnitude. The identity reference uses privileged labels unavailable at inference.

| Primary surface sample, each panel has 61 category pairs | Original pairs | Second pairs |
|---|---:|---:|
| EEG-assigned gain over unchanged | 0.46% | 2.78% |
| Identity-supplied gain over unchanged (99% interval) | 2.46% [1.25, 4.06] | 3.14% [0.92, 6.00] |
| Extra percentage points from correct identity (99% interval) | 2.00 [0.24, 4.73] | 0.36 [0.01, 0.85] |
| Categories with lower mean loss under supplied identity than unchanged | 47/61 | 44/61 |

Both panels passed the registered diagnostic. On disjoint grading points the identity correction added 2.04 and 0.35 points respectively; the second panel interval there narrowly included zero. Although the assignment penalty appeared larger on the original panel, the paired panel contrast was uncertain (second minus original −1.64 points, 99% interval −4.40 to +0.25).

This identifies a reproducible role for correct correspondence within this acquisition. Identity labels let the local movie-derived edits outperform the unchanged shape on average on two object-disjoint panels. The improvement still leaves errors in both the movie proposal and EEG-supplied magnitude. A new encoder should be judged by the surface cost of its assignment errors as well as its count of correct identities.

[Protocol](PROTOCOL.md) · [Category costs](categories.csv) · [Full estimates](results.json)
