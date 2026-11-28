# The five training meshes held useful shapes, but EEG weights did not select them reliably

For 244 evaluation targets, the decoder received a known category and one pooled EEG query. Its five candidate shapes and corresponding movie embeddings came entirely from the training split. A movie similarity score weighted each possible candidate when estimating surface error. The target movie entered only the separate visual control.

| Returned surface | Mean surface error reduction versus the training category average (99% category interval) |
|---|---:|
| Training mesh selected using EEG | −67.69% [−109.05, −39.36] |
| Same selector given the actual movie | −37.47% [−71.83, −14.17] |
| Coordinate blend of the five meshes using EEG weights | −20.72% [−38.85, −8.54] |
| Best of five selected with target geometry | +41.12% [29.84, 52.66] |

Correct EEG versus exchanging the query gave 2.08% lower error [−4.43, 8.08]. EEG selection gave 37.23% higher error than the training medoid. The locked promotion rule was missed. All 488 unchanged baseline losses reproduced the earlier ledger. The evaluator-informed reference selects against the primary target point set and holds that selection fixed for the disjoint grading points. It measures headroom unavailable during inference.

The category average is the safer starting surface in this setting. Even an actual movie embedding under the fixed weighting rule often leads to a costly choice in aggregate. A learned predictor of geometric error between a query and a training mesh would need to beat that average with true movie input on development data before EEG training is justified. Training-mesh selection and earlier selection among supplied test movies grant different information and should be presented separately.

[Locked protocol](PROTOCOL.md) · [Both samples](results.json) · [Paired target losses](costs.csv)
