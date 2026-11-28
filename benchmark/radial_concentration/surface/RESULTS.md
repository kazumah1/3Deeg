# A silhouette-predicted radial edit improved surface error across held categories

| Driver of the radial edit | Lower mean squared surface error versus unchanged (99% category interval) |
|---|---:|
| Measured target property | 1.67% [0.66, 3.16] |
| Predicted from movie silhouettes | 0.94% [0.47, 1.51] |
| Predicted directly from EEG | 0.02% [−0.30, 0.33] |

The visual edit also beat exchanging the sibling silhouette predictions by 2.15% [1.13, 3.39]. Direct EEG gave 0.25% versus exchanged EEG [−0.42, 0.94] and −0.10% versus schedule [−0.58, 0.32]. The measured and visual criteria passed; the neural criterion missed. Each prior came from three support meshes. All 1,220 unchanged costs reproduced the existing ledger. The analysis pooled ten overlapping sibling pairs per category across 61 categories on the 305-object development set. The model estimates radial changes without target geometry; the measured-property control uses privileged target points disjoint from grading points.

This yields a small end-to-end visual gain for a rotation-invariant property. It does not establish a gain over the other visual decoders or transfer to an independent acquisition. The readout and editor are now suitable for a fixed-method test in the omitted categories before considering a neural architecture change.

[Protocol](PROTOCOL.md) · [Full results](results.json) · [Per-object and donor ledger](costs.csv)
