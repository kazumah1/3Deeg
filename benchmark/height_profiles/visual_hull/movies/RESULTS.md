# What can we reconstruct from the actual stimulus movies?

The correct movie yielded a closer surface than exchanging it for another movie from the same category. The category-average shape was still considerably closer to the target. The movie reconstruction therefore missed the locked criterion for advancing to EEG.

| Comparison on 305 development objects in 61 categories | Change in surface error using the correct movie hull | 99% category-bootstrap interval |
|---|---:|---:|
| Four same-category movie swaps, primary grading points | 4.11% lower | 0.61% to 8.15% lower |
| Category-average baseline, same grading points | 150.67% higher | 98.97% to 212.54% higher |
| Four same-category swaps, disjoint grading points | 4.20% lower | 0.65% to 8.22% lower |

Each reconstruction used ten frames. Four objects required the fallback for insufficient agreement across silhouettes. Camera orientation was fitted on other categories. The second set of points checks sensitivity to surface sampling on the same objects. It is not an independent object replication. The results apply to the development set and this reconstruction method.

The [known-camera control](../RESULTS.md) used outlines derived from the meshes. The difference between experiments leaves several explanations open, including camera elevation, frame centering, projection assumptions and mask quality. A next diagnostic is to overlay projections of known development meshes on the corresponding frames and measure outline agreement across views. Keep the EEG readout frozen while diagnosing this visual step.

[Locked protocol](PROTOCOL.md) · [Per-object costs](costs.csv) · [Summary estimates](results.json)
