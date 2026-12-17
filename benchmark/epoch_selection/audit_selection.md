### real / ours: 12 participants, 24 runs

| epoch chosen by | test top-1 | 95% CI over participants | share of test_max gain lost |
|---|---|---|---|
| val_nll | 1.97% | [1.45%, 2.55%] | 85% |
| val_top1 | 2.59% | [1.88%, 3.33%] | 69% |
| last20 | 2.37% | [1.56%, 3.30%] | 75% |
| final | 2.37% | [1.56%, 3.33%] | 74% |
| test_max | 5.24% | [4.43%, 6.13%] |  |

### real / upstream: 12 participants, 24 runs

| epoch chosen by | test top-1 | 95% CI over participants | share of test_max gain lost |
|---|---|---|---|
| last20 | 2.68% | [1.96%, 3.50%] | 69% |
| final | 2.72% | [2.00%, 3.56%] | 68% |
| test_max | 5.58% | [4.63%, 6.66%] |  |

### shuffled / ours: 12 participants, 24 runs

| epoch chosen by | test top-1 | 95% CI over participants | share of test_max gain lost |
|---|---|---|---|
| val_nll | 1.24% | [1.01%, 1.48%] | 106% |
| val_top1 | 1.26% | [0.94%, 1.60%] | 106% |
| last20 | 1.65% | [1.27%, 2.04%] | 88% |
| final | 1.68% | [1.27%, 2.11%] | 87% |
| test_max | 3.62% | [3.33%, 3.94%] |  |

### real minus shuffled labels, paired over 12 participants

| epoch chosen by | difference (points) | 95% CI |
|---|---|---|
| val_nll | +0.72 | [+0.09, +1.39] |
| val_top1 | +1.32 | [+0.50, +2.13] |
| last20 | +0.72 | [-0.17, +1.66] |
| final | +0.69 | [-0.23, +1.71] |
| test_max | +1.62 | [+0.72, +2.60] |

Chance: 1.39%.
