# Overall aspect is a useful surface control when its true value is supplied

On 305 development objects, two disjoint mesh samples agreed on the width-to-height ordering for 595/610 sibling pairs. Editing the three-sibling mean shape with the correct pair difference cut error by 8.57% against leaving it alone. Both measurements use the packed y-axis as height. The actual stimulus silhouette failed to supply this measurement reliably.

| Development measure | Estimate | 99% category interval |
|---|---:|---:|
| Mesh-sample ranking agreement | 97.54% | 95.41–99.18% |
| Silhouette-to-mesh ranking agreement | 47.54% | 39.84–55.41% |
| True-mesh edit gain over unchanged | 8.57% | 4.16–12.71% |
| True-mesh edit gain over exchanged measurement | 28.87% | 20.60–35.85% |
| Silhouette edit gain over unchanged | −0.78% | −3.43–1.86% |
| Silhouette edit gain over exchanged measurement | 4.00% | −1.55–10.18% |

Gains are relative reductions in mean symmetric squared Chamfer distance. The scalar edit preserves volume and uses both siblings' measurements. All 1,220 unedited per-target costs reproduced the earlier shape-prior scores. The 610 pairs share objects, so uncertainty uses 61 category units.

**Axis check.** In a separate exploratory comparison, each category's choice of vertical axis was learned using the other 60. All 61 fits selected z. Held-category agreement reached 57.38% (49.84–65.08%), an improvement over y of 9.84 percentage points (−3.77 to +23.44). Neither lower bound passed its threshold. This motivates checking native-to-render coordinate transforms against the stimulus camera. It does not establish which axis was used in rendering.

**Decision.** Preserve the true-mesh edit as a positive control. Directly comparing image-box dimensions with native mesh spans missed the qualification rule for EEG. Before another neural fit, verify whether projecting the correct mesh through the stimulus camera reproduces its silhouette. An unresolved rendering transform limits what a failed image-to-mesh comparison can tell us.

[Locked primary design](PROTOCOL.md) · [Per-target costs](costs.csv) · [Exploratory axis check](AXIS-CHECK.md) · [Axis results](axis-results.json)
