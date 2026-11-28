# The correct movie improves distance under multiple metrics; close-match coverage remains uncertain

The archived silhouette edits bring typical points closer to the target on the 122-object second panel. The effect survives removing the squared-distance weighting. The second grading sample gave a 1.90% unsquared-distance gain over unchanged, consistent with 1.89% on primary points.

| Primary measure | Correct movie versus unchanged | Correct movie versus exchanged edits |
|---|---:|---:|
| Reduction in symmetric mean unsquared distance | 1.89% (0.29 to 3.70%) | 5.87% (2.44 to 9.66%) |
| Reduction in sum of directional median distances | 2.10% (0.02 to 4.40%) | 6.62% (2.51 to 11.19%) |
| Increase in sampled-point F1 at radius 0.05 | 0.30 points (−0.81 to +1.45) | 1.44 points (−0.02 to +3.46) |

Intervals are paired 99% whole-category bootstraps. The predicted-to-target mean distance decreased 2.13% versus unchanged; the target-to-predicted mean decreased 1.63%, with the latter interval narrowly spanning zero. F1 averages per-object harmonic means of point precision and recall. Mean F1 was 33.48% for the correct edit, 33.19% for unchanged and 32.04% for exchanged edits. The tolerance is 5% of the object's normalization radius. These percentages depend on point density, sample size and tolerance. Neither panel established improved F1 versus unchanged at the locked threshold.

**Symposium implication.** Correct movie measurements improved geometric proximity in the existing surface benchmark. The measured gain persists for unsquared and median distances. A claim that the decoder recovers more local surface detail would exceed these results. This audit examined the visual model on existing objects; it supplies no new neural decoding evidence.

Reconstructed 1,464 squared-Chamfer values matched the prior ledger within 1e-8 across three arms, two object panels and two samples per mesh. [Locked protocol](PROTOCOL.md) · [Directional distances and coverage for each object](scores.csv) · [Full intervals](results.json)
