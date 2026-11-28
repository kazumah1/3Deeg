# Sampling density determines whether apparent orbit variation is measurable

For each pair of same-category objects, compare which has more variable projected width relative to height over its stimulus movie. Two interleaved grids of 20 frames agreed on 578 of 610 development rankings (94.8%; 99% category interval 92.0–97.2%). The earlier five-frame grids agreed on 44.6%. Excluding every pair containing any of the 26 pilot objects retained 279 objects, 519 pairs and all 61 categories. Category-balanced dense agreement was 95.5% (92.7–98.0%) versus 45.0% for sparse grids. Both dense estimates exceeded the locked 80% threshold.

All 12,200 frames yielded usable masks. All 3,050 sampled views shared with the original extractor reproduced their six silhouette measurements, and all 26 pilot records reproduced. Agreement measures sampling stability within one movie; it does not establish the accuracy of the foreground contour or the object's physical proportions.

**Endpoint sensitivity.** The first five transitions often had unchanged outline measurements (88.5–96.7% of movies), as did the last four (83.0–96.7%). Restricting the statistic to the middle 30 frames preserved 94.9% of full-window pair rankings (92.1–97.2%); interleaved 15-frame grids within that middle window agreed on 93.4% (89.8–96.6%). The full-window statistic therefore includes near-static endpoints yet remains closely related to variation in the middle portion. This is a distribution across frames sampled uniformly in time. Uniform coverage in camera angle has not been established.

[Development protocol](PROTOCOL.md) · [Sampling results](results.json) · [Per-object measurements](objects.csv) · [Endpoint sensitivity](endpoint-results.json) · [Conditional EEG protocol](EEG-PROTOCOL.md)

## Transfer to objects outside development

On 122 objects in 61 same-category pairs, the two 20-frame grids agreed on 59/61 rankings (96.7%). One of 4,880 sampled frames required the locked nearest-valid replacement. The neural mapping received no supervised examples from each evaluation category. These objects were new to the orbit endpoint, although previous project studies examined other endpoints on them.

| Source | Correct pairs | 99% category interval |
|---|---:|---:|
| First-frame silhouette | 44/61 (72.1%) | 55.7–86.9% |
| EEG during rotation | 29/61 (47.5%) | 31.1–63.9% |
| EEG during static presentation | 31/61 (50.8%) | 36.1–67.2% |
| Recording order | 31/61 (50.8%) | 34.4–67.2% |
| Dynamic EEG predicting the residual after first-frame appearance | 29/61 (47.5%) | 31.1–63.9% |

**Decision.** The visual label remained stable and a single frame contained information about how much the outline would change during the movie. Dynamic EEG missed all transfer criteria. The earlier above-chance ten-frame development estimate is insufficient evidence for an EEG rotation result. Both the object panel and target measurement changed, so this comparison cannot apportion the difference between those changes. The study measures a property of projected outlines; it does not decode metric 3D shape. [Transfer scores](transfer-results.json) · [Pair decisions](transfer-pairs.csv)
