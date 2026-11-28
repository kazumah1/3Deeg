# Fused visual edits favored correctly matched EEG on both object panels

| Panel | Correct pair assignments | Surface gain vs exchanged EEG | Vs unchanged | Vs recording order |
|---|---:|---:|---:|---:|
| Original | 42/61 | 11.03% [−3.11, 23.37] | 3.06% [−5.14, 10.23] | 9.19% [0.03, 18.89] |
| Second | 40/61 | 13.58% [0.14, 28.61] | 4.76% [−1.79, 13.03] | 2.89% [−4.68, 14.14] |

Brackets are paired 99% category-bootstrap intervals. Every mean favored correct EEG, but none of the three comparisons had a positive lower bound on both panels. The direct original-minus-second difference in absolute swap benefit was −0.00070 squared surface units [−0.01448, 0.01098]. Thresholds differed across panels without evidence that the underlying benefits differed.

The object IDs are disjoint across panels and absent from the mesh-fitting roster. Original-panel identity labels were used previously for confidence calibration. This analysis uses only the unscaled assignment sign; historical panel reuse and common viewers still limit independent confirmation. The scorer reproduced all three second-panel estimates and bounds to 1e−10 percentage points before interpreting the original panel. Fused scores exist for only the primary grading sample.

[Protocol](PROTOCOL.md) · [Scorer](score.py) · [Results](results.json)
