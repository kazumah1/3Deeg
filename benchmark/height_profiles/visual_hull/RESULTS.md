# Known-camera outline intersections recover object-specific surfaces

On 305 development objects, ten virtual silhouette directions gave 43.48% lower mean surface error than two orthogonal directions (99% category interval 35.81–50.70%). The ten-view shape beat a different same-category object's hull by 80.77% [75.51, 84.80] and the three-support category-average baseline by 68.14% [57.63, 75.55]. Grading a second disjoint set of surface points yielded 43.47% lower error versus two views. The registered positive-control criteria passed.

For each horizontal slice of the object, we intersect strips defined by the projected left and right outline boundaries. Ten angles across half a turn narrow the possible cross-section compared with two. The output fills concavities and hidden holes that these intervals cannot see. Extra viewpoints helped under this specific rendering geometry even with those limitations.

Source projections came from disjoint points on the target mesh. They used its native coordinates and a known level orthographic camera. This is a privileged estimate of what calibrated outlines can convey, not a result for the stimulus videos or EEG. The next useful feasibility check is to recover camera direction, scale and centering from development movies, validate against known geometry, and require a gain over the category average before attaching any EEG readout.

[Protocol](PROTOCOL.md) · [Scores](results.json) · [Per-object costs](costs.csv)
