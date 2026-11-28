# Only 22 pairs distinguish EEG from the matched-size schedule direction

The 61 EEG assignments and the corresponding recording-order assignments chose the same direction in 39 categories and opposite directions in 22. Neither rule produced a zero edit. At the same edit size, the 39 agreeing assignments returned identical shapes. All differences in the pooled endpoint therefore came from the remaining 22 categories.

| On the 22 disagreements | EEG wins | Exact 99% interval for win rate | Two-sided sign-test p |
|---|---:|---:|---:|
| Correct movie identity assignment | 13/22 | 30.5–83.8% | 0.523 |
| Lower pair-mean squared surface distance | 15/22 | 38.8–89.8% | 0.134 |
| Lower pair-mean unsquared surface distance | 14/22 | 34.5–86.9% | 0.286 |

On primary squared distance, EEG improved the surface on 12 of the 13 disagreements where it selected the correct movie and on three of the nine where it selected the wrong movie. A movie-to-edit prediction can itself miss the target. On the other point sample EEG won 14/22 for both metrics. Those samples reuse the same assignment and meshes.

The full-panel squared-distance reduction over matched-size schedule was +2.32%. Removing mushrooms alone reduced it to +0.40%; all 61 leave-one-category-out estimates ranged from +0.40% to +2.52%. The corresponding unsquared estimate fell from +1.23% to +0.55% without mushrooms. This influence analysis preserves the observed sign while showing the magnitude depends strongly on one category. No exclusion was applied to the primary experiment.

For the symposium, report that the candidate-assisted model beat reversed EEG and unchanged under the prior comparison. The more demanding direction control has only 22 informative disagreements and still leaves the independent contribution of EEG unresolved. An independent presentation-order experiment would address a different evidentiary gap than repeating the point sampling.

[Locked diagnostic](PROTOCOL.md) · [Category-level differences](pairs.csv) · [Both samples and intervals](results.json)
