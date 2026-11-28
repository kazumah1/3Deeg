# Known-view projections recovered local-width variation across categories

| Input to the same ridge readout | Primary local direction accuracy (99% category interval) |
|---|---:|
| Orthographic point projections, level camera | 74.26% [71.19, 77.17] |
| Orthographic point projections, 30° elevation | 61.43% [57.83, 64.94] |
| Measured widths from the actual stimulus movies | 51.64% [48.55, 54.67] |

The level projection beat the real movies by 22.62 percentage points [18.67, 26.58]. Separate grading points gave a 21.64-point advantage. All 305 objects and 610 within-category pairs were retained. Projected points were disjoint from both grading subsets. The held-category ridge and local-width target stayed fixed; each projected condition trained its own ridge on the corresponding features.

Controlled inputs recover height-dependent width after removing each axis's overall width. Camera elevation matters in this idealized setup. Real movies also differ in orientation, perspective, segmentation, scale and source/render correspondence; the comparison cannot assign their gap to elevation alone. This supports checking alignment of actual orbits on development assets before further neural training. These projections were synthesized from known target geometry and provide a visual positive control only.

[Protocol](PROTOCOL.md) · [Both samples](results.json)
