# Calibrating width changes did not improve the visual decoder

Across 305 development objects in 61 categories, the existing silhouette model reduced surface error by **3.48%** versus leaving the category shape unchanged (99% category interval 1.71–5.33%). Each category was withheld from learning its width mapping. Three other meshes within that category still supplied the starting shape, and both sibling movies were supplied at inference.

| Comparison | Reduction in mean surface error | 99% category interval |
|---|---:|---:|
| Calibrated versus unchanged | +2.34% | +1.54 to +3.12% |
| Calibrated versus swapped calibrated edits | +5.69% | +4.10 to +7.23% |
| Calibrated versus existing optical model | −1.18% | −2.47 to +0.01% |
| Magnitude-only calibration versus existing optical model | −1.24% | −2.45 to −0.22% |

Larger predicted changes in the inner calibration folds had the correct direction 68.0% of the time, versus 56.0% for smaller changes. Those are descriptive frequencies across reused calibration folds. Using those frequencies to discount the proposed change, and replacing its size by the bin's mean true size, preserved an object-specific surface benefit but missed the promotion criterion. Magnitude replacement alone worsened mean error. This two-bin test does not settle the value of all possible calibration methods.

**Decision.** Retain the existing continuous silhouette model as the positive visual control. Results from the 11 omitted categories had shown undersized changes on average; the 61-category development test now shows why that observation alone is insufficient reason to replace individual edit magnitudes. The omitted-category panel was not rescored or used to fit these rules. It previously informed the choice of question. No EEG or GPU work was used.

All 1,220 unchanged costs matched the prior geometry ledger. There were 610 overlapping sibling pairs; uncertainty used the 61 categories as units. [Locked design](PROTOCOL.md) · [All object costs](costs.csv) · [Calibration parameters](calibrators.csv) · [Intervals](results.json)
