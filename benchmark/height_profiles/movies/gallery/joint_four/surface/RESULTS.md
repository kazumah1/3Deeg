# Four-way identification improved without a demonstrated improvement in surface loss

Joint EEG matching identified 113/244 objects against 58/244 for recording order and 87/244 for independent EEG picks. On those exact targets, the primary surface comparisons were:

| Comparator | Percent reduction in mean surface error with joint EEG (99% interval) |
|---|---:|
| Joint recording-order assignment | +3.64% [−0.97, +8.60] |
| Uniform random assignment | +3.51% [−0.02, +7.24] |
| Unchanged category shape | +0.63% [−3.15, +4.25] |
| Independent EEG picks | −1.06% [−4.88, +2.89] |

The second point sample preserved all four directions. None cleared the primary lower-bound criterion. Across 488 object/sample observations the independent, uniform and correct-movie surface costs matched the archived values within 1e−10. These object panels shared viewers, categories and a closed four-candidate gallery. More correct movie choices need not lower the total shape error: movie identification weights every hit equally, while surface loss reflects the size and direction of each particular edit.

[Locked protocol](PROTOCOL.md) · [Full estimates](results.json) · [Per-object losses](costs.csv)
