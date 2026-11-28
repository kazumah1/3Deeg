# The movie model recovered some width directions but underestimated the changes

For each sibling pair we asked which object was wider along two horizontal axes at four heights. Across the 11 equally weighted omitted categories, two disjoint mesh samples agreed on direction 96.6% of the time (99% category interval 93.2–99.4%). The movie model agreed with the measured direction 59.7% of the time (52.8–72.2%). Its average absolute change was 0.108 in the editor's clipped half-log units; the corresponding mesh measurement was 0.228. That ratio describes average sizes, not a fitted corrective multiplier.

| Replacement in the movie-derived edit | Surface improvement over the movie edit in percentage points of unchanged error | 99% category interval |
|---|---:|---:|
| Supply true directions only | 2.08 | 0.36 to 6.92 |
| Supply true magnitudes only | 2.73 | −1.53 to 8.54 |
| Supply both | 7.23 | 2.86 to 14.84 |

Because the two changes interact, the two single repairs do not add to the joint gain. Averaging over the two orders of repair allocated 3.29 points to direction (1.09–10.00) and 3.94 to magnitude (0.60–9.03). Their paired difference was −0.65 points (−6.75 to +7.04). Neither dominates by the locked rule. Disjoint grading points gave a similar difference of −0.74 points. These are diagnostics for the paired visual surface editor. They use widths from evaluation meshes, unavailable during decoding.

**Decision.** Keep direction prediction as a distinct target for the visual model: it transfers above chance across these categories and is measured reliably. A global increase in edit size could amplify the many incorrect directions. Before altering the editor, use development objects to calibrate direction and magnitude separately, withholding whole categories during fitting. Compare actual surface error against the frozen optical model and unchanged prior before any new EEG fit. This 42-object panel has already guided multiple decisions and cannot serve as independent confirmation of a revision.

The check replayed all 84 optical and true-mesh costs for 42 objects on two samples. The 168 width comparisons come from 21 pairs; intervals resample the 11 categories.

[Locked protocol](PROTOCOL.md) · [Width predictions and independent measurements](widths.csv) · [Surface costs](costs.csv) · [Bootstrap results](results.json)
