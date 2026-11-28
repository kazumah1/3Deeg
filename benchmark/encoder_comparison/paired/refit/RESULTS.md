# Does refitting the EEG encoder improve the paired shape decoder?

The shared encoder missed the predeclared improvement criterion. Each assignment matched two same-category EEG targets to two supplied movies. Correct assignments measure identification. The surface comparisons measure whether that choice gave a closer 3D surface at the archived edit size.

| Panel | Point sample | Pairs correct | Surface gain over archived decoder | Over unchanged surface | Over reversed assignment |
|---|---|---:|---:|---:|---:|
| original | primary | 33/61 | -0.50% [-2.30, +1.13] | -0.04% [-1.97, +1.68] | +0.48% [-3.25, +3.98] |
| original | second | 33/61 | -0.48% [-2.23, +1.12] | -0.05% [-1.99, +1.67] | +0.48% [-3.29, +3.99] |
| second | primary | 33/61 | -2.15% [-8.33, +0.38] | +0.69% [-3.14, +3.64] | +2.61% [-5.40, +9.17] |
| second | second | 33/61 | -2.17% [-8.29, +0.36] | +0.70% [-3.14, +3.65] | +2.63% [-5.39, +9.21] |

Positive values indicate lower mean surface error. Brackets give paired 99% category-bootstrap intervals. The archived decoder correctly assigned 42/61 original pairs and 40/61 new pairs. The second point sample repeats surface measurement on the same assignments.

One A10G fit completed 200 epochs. The lowest validation negative log likelihood was 4.1365 at epoch 12 (one-based). At that checkpoint, validation category top-1 accuracy was 2.1% and top-5 was 9.8%. Validation used 61 distinct objects and ten viewers with repeats averaged before classification. Held-out assignment used the average of two separately encoded records per object per viewer. The ridge movie readout and the encoder were both fit without either test panel. Earlier studies used the same panels. Architecture, readout and viewer weighting differ from the archived decoder, so this experiment evaluates the complete alternative.

[Locked protocol](FULL-REFIT.md) · [Assignments](refit-choices.csv) · [Numerical results](refit-scores.json) · [Modal run](https://modal.com/apps/kazuh/main/ap-P6Ht9HJrfQgp8VgTdxOG0W)

**Compute.** The Modal app stopped after about 22 minutes with zero active tasks. The per-app usage report showed $0.4814, and the workspace billing summary showed $0 net billed after credits and the network allowance. Held-out inference and scoring ran locally.
