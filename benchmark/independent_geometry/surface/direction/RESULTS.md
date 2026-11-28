# EEG-guided direction reduced surface loss at both fixed edit sizes

On the archived 61 pairs, choosing the edit direction with EEG beat a fair coin even when both rules used exactly the same edit size. The earlier 4.95% contrast changed both size and direction. The table isolates direction by fixing the size within each row.

| Edit size | EEG vs random | Recording order vs random | EEG vs recording order |
|---|---:|---:|---:|
| Pair-specific size supplied by EEG | 3.40% [0.78, 6.73] | 1.10% [−2.62, 4.63] | 2.32% [−0.26, 7.91] |
| Full movie edit for every pair | 5.61% [1.14, 10.44] | 2.80% [−2.93, 8.35] | 2.89% [−1.38, 9.88] |

Entries are percent reductions in mean squared surface loss and exploratory 99% paired category-bootstrap intervals. Random choice is its exact expected loss over the two directions. The second surface sample reproduced the pattern on the same objects. Each head-to-head interval includes zero, so the advantage over random choice cannot identify how much signal came from recording order. Differences between the two rows also do not establish a preferred edit size.

[Protocol](PROTOCOL.md) · [Both samples](scores.csv) · [Reproduction script](score.py)
