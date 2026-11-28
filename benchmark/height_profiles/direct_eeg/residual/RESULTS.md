# Did EEG correct the visual model's remaining geometry error?

Adding a direct EEG correction to the supplied movie features increased average surface error by 0.15% relative to the same movie model alone. The 99% interval ranged from 1.04% worse to 0.66% better. The combined model improved over the unchanged shape, but the extra neural input missed its incremental decision rule.

| Combined model compared with | Reduction in surface error | Paired 99% category interval |
|---|---:|---:|
| Movie only | −0.15% | −1.04 to +0.66% |
| Same movie with sibling EEG corrections exchanged | +1.25% | −0.39 to +2.89% |
| Same movie with a recording-schedule correction | +0.72% | −0.12 to +1.58% |
| Unchanged category mean | +3.34% | +1.38 to +5.39% |

At the width-prediction stage, the correction increased mean squared error by 7.93% (99% interval 1.81–15.63%) relative to movie only. Surface grading adds clipping and shrinkage and weights geometric errors differently, so a similar change in Chamfer is not expected.

The 305 development objects covered 61 categories. Each outer fold omitted entire categories. EEG learned the errors of movie predictions generated in separate inner category folds. Two movies, two sibling EEG responses pooled across ten viewers, and three known-category support meshes were available to the combined model. The held targets' meshes entered grading only. All 1,220 movie-only and unchanged object/donor costs reproduced the earlier surface ledger.

**Decision.** Keep the movie-only model as the visual comparator. For this fixed readout, the improvement relative to a plain category shape does not establish added value from EEG. The interval against movie only puts a useful scale on any advantage still compatible with these development results. A new acquisition or representation remains a distinct test. [Protocol](PROTOCOL.md) · [Paired costs](costs.csv) · [Numerical results](results.json)
