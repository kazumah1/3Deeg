# Dynamic EEG and variation in the projected outline

With all ten cached views defining the target, dynamic EEG ranked the sibling with greater variation in apparent width-to-height ratio on 59.5% of pairs, versus 49.7% for static EEG and 51.5% for recording order. A single stimulus frame supported 64.1% accuracy. The static and dynamic readouts used the same number of time bins over different presentation durations. These percentages concern a property of the stimulus projection, not a calibrated 3D surface.

| Development diagnostic | Estimate | 99% interval across categories |
|---|---:|---:|
| Dynamic EEG ranking | 59.5% | 52.0–67.0% |
| Static EEG ranking | 49.7% | 42.6–56.7% |
| Recording order ranking | 51.5% | 44.9–58.0% |
| First-frame visual ranking | 64.1% | 57.2–70.5% |
| Dynamic minus static | +9.8 points | −1.0 to +21.1 |
| Dynamic minus order | +8.0 points | −0.7 to +17.0 |
| Agreement between interleaved five-frame rankings | 44.6% | 36.6–52.8% |

**Decision.** Neither the 80% label-stability rule nor the paired specificity comparisons passed. The above-chance dynamic estimate describes the ten-frame summary on these development objects. It cannot establish preferential neural tracking of true orbit variation. A single view already contains features associated with the summary.

**Dense-frame follow-up.** On a fixed subset of 26 movies across 13 categories, both five-frame grids ranked the pair the same way in 8/13 cases. Two interleaved 20-frame grids agreed for 12/13. All 260 original measurements on this subset reproduced exactly, and all 1,040 newly sampled frames produced valid masks. No cached development mask met the selected tiny or near-full criteria. These checks support a sampling-density explanation worth testing. They do not independently validate the foreground contours. The subset is small and uses one pair per category.

Before testing a new neural model, extract a denser visual target across development movies and verify its frame-grid reliability. A prospective EEG comparison would then need fresh objects, a first-view control and the same recording-order control. Do not promote the exploratory 59.5% as a symposium claim of 3D shape decoding.

[Protocol](PROTOCOL.md) · [All pair decisions](pairs.csv) · [Intervals](results.json) · [Dense-frame protocol](FRAME-CHECK.md) · [Dense measurements](dense-frames.csv)
