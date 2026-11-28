# Movie outlines supplied some information about useful edit size

The model trained on surface costs from other categories. Among 610 sibling pairs, it applied the larger radial change to 387 pairs, the smaller to 156, and left 67 unchanged. Both siblings received opposite signed edits.

| Comparator | Reduction in mean paired surface error, % (99% category interval) |
|---|---:|
| Unchanged support shape | 1.184 [0.441, 2.042] |
| Same chosen sizes reassigned within category, with movie-predicted directions | 0.218 [0.038, 0.414] |
| One magnitude learned on training categories, with movie-predicted directions | 0.078 [−0.105, 0.279] |
| Existing silhouette editor | 0.247 [−0.187, 0.718] |

The assignment of sizes helped relative to exchanging them. The simpler common-size policy performed nearly as well, and the comparison with the existing editor was also inconclusive. Keep the existing reference. The best of five actions selected using each target pair's grading meshes gave 3.041% [2.273, 4.093] versus unchanged. That is a descriptive upper bound for these actions, including selection on grading noise.

The five folds excluded entire categories from cost regression. Each pair used three other meshes from its known category for the starting surface. All 610 unchanged pair costs reproduced the archived costs within 1e−8. This test reused the 305 development objects and assessed visual inputs only. The four-comparison promotion criterion was missed. Further tuning on these objects cannot independently confirm the effect.

[Locked protocol](PROTOCOL.md) · [Score summary](results.json) · [Pair decisions](pairs.csv)
