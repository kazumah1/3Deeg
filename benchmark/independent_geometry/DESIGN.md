# What could the independent six-category pilot resolve?

The reported design has 13 objects in each of six categories. A proposed split reserves five distinct objects per category for the known-category prior and eight for evaluation. Across categories that leaves 30 support objects and 48 evaluation objects, or 24 disjoint same-category pairs. A seeded-by-identity deterministic hash defines membership and pairs without EEG or grading costs. All repeats and viewers of an object stay together. This is a proposed design for the reported inventory; no real external manifest or EEG was available for this check. [Published design, section 3.1](https://proceedings.mlr.press/v282/masclef26a.html)

## Why the comparison with schedule has low sensitivity

Only pairs where EEG and schedule assign different identities distinguish the two methods. With an exact two-sided sign test at 1%, seven disagreements are insufficient even if EEG wins all seven. Eight disagreements require eight EEG wins; twelve require eleven. The current EEG-3D comparison had 22 disagreements among 61 pairs, making 36% a useful sensitivity scenario, not a prediction about the external recording.

| Assumed fraction of pairs in disagreement | If EEG wins 65% of disagreements | If it wins 75% | If it wins 90% |
|---|---:|---:|---:|
| 36% | 1.6% | 5.7% | 28.8% |
| 50% | 2.8% | 11.3% | 52.8% |

Entries give the probability of passing the 1% two-sided test in the favorable direction with 24 independent evaluation pairs. Calculations integrate over the exact binomial distribution of the number of disagreements and, conditional on that count, the number EEG wins. The null treats directions as exchangeable on disagreements. Pairs sharing a category, participants, schedules or a fitted readout can be correlated; the table is a planning scenario, not an inferential guarantee or a forecast of actual power. Under the 36%/75% scenario, 132 independent pairs first reach 80% sensitivity. That number is illustrative and is not a recruitment requirement. Sampling more surface points cannot produce more independent object pairs.

## How to use the data when available

Prioritize the continuous paired difference in surface error between correct and exchanged EEG under the frozen movie-assisted edit, with unchanged and movie-only controls, subject-level and category-level results, and uncertainty appropriate to the tested population. Make the sign/direction comparison with recording order a prespecified diagnostic; a nonsignificant result on 24 pairs would have limited evidentiary value. Inspect actual randomization logs and participant coverage before committing to an inferential test. Lock the surface metric, mapping, assets, exclusions and inference rule before examining EEG outcomes. Report results on these six categories separately from broader category-generalization claims.

Run `python design.py` for sensitivity scenarios or `python design.py --manifest path/to/trials.csv` for a proposed object roster. See the parent readiness note for manifest fields. Verify underlying asset identity and near duplicates before freezing the roster; the utility checks exact file content and reports repeat coverage. The smoke check used synthetic metadata matching the published counts and verified 24 disjoint pairs, invariant object assignments under trial-row shuffling, and exact rejection thresholds against an independent binomial-test implementation for 1–69 disagreements. [Numerical tables](sensitivity.json) · [Metadata readiness](README.md) · [Current EEG/schedule disagreements](../height_profiles/movies/gallery/direction/RESULTS.md)

[Check within-viewer order coverage](order/README.md) using acquisition round and position before locking the reversal analysis.
