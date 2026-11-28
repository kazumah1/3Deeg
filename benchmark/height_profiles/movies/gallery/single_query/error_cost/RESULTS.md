# Why 75 correct identifications did not establish a shape improvement

With the paired silhouette edits fixed, two things determine average surface error: how often the EEG picks the correct movie, and which objects it gets right. Each object has two measured costs. Identity accuracy weights every target equally; surface error weights a mistake by the difference between those costs. In 77 of 122 second-panel targets the true movie produced the better edit. For the remaining 45, choosing the true identity did not improve on the alternative edit for that target.

| Second-panel primary result | Estimate | 99% category interval |
|---|---:|---:|
| EEG identification accuracy | 61.5% | 52.5–70.5% |
| Break-even accuracy if correctness is independent of edit costs | 66.0% | 59.6–80.2% |
| Shape gain at the observed accuracy under independent error placement | −0.65% | −2.39 to +1.33% |
| Shape gain with the observed EEG decisions | +2.72% | −1.12 to +6.64% |
| Gain attributable to which objects EEG got right | +3.36 percentage points | −0.13 to +6.84 |

Positive gain means lower error than the unchanged category shape. The last row subtracts the independent-placement estimate from the observed gain using the same objects. Under 20,000 random reassignments preserving the number of pairs with zero, one and two correct choices, the two-sided placement p-value was 0.0514. Placement was favorable on average, but these data leave its repeatability unresolved. The two independent grading samples of the same meshes gave placement estimates of +3.36 and +3.37 points. The earlier original panel gave +2.42 and +2.41 points. It reuses the same categories and viewers.

**Implication.** A fixed accuracy target for the team would conceal how the decoder behaves. A better candidate selector could improve identification while correcting mainly low-cost errors. Better geometry prediction could improve the returned shape at identical identification accuracy. Grade proposed changes on both object identity and paired surface costs, including the unchanged-shape option. Estimating when to leave the shape alone requires a rule that can operate without the target mesh; privileged costs here are evaluation labels.

The calculation reproduced all 488 archived two-candidate object-by-sample rows across both panels. No training or new EEG inference was needed. The break-even estimate is conditional on this decoder, these candidates and equal correctness probability across objects; none of the bootstrap draws required discarding a nonpositive cost gap.

[Protocol](PROTOCOL.md) · [All numerical results](results.json) · [Original single-query experiment](../PROTOCOL.md)
