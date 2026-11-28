# Average mesh color was readable from movies, with little change in EEG-selected surface error after removal

For a pair of training-set objects from the same category, a movie readout fitted on other categories ranked their mean mesh RGB channels correctly 70.85% of the time (99% category interval 65.90–75.52%). This validates the chosen appearance proxy across the development categories.

Removing all three learned directions changed 12/244 EEG-selected movies and reduced the correct count from 87 to 84. Three random directions changed one choice, and three directions learned from shuffled colors changed four. Mean surface loss after true color removal was 0.059% higher than intact [−0.259, 0.413]. The increase versus random removal was 0.068% [−0.249, 0.416]; versus shuffled-color removal it was −0.930% [−3.201, 0.285]. The second grading sample gave 0.059% higher error versus intact. The locked surface criterion was missed. Using only the three learned directions selected 66/244 correct movies.

These are hard choices within represented categories from a frozen matcher pooled across ten viewers. Relative insensitivity to these three linear directions does not establish color invariance or isolate shape from appearance. Shaded movie colors, spatial texture, and color information shared with other directions remain untested by this removal.

Replay with the project environment using the shared [ablation script](../width_directions/run.py) and the argument `--property color`. [Locked protocol](PROTOCOL.md) · [Numerical results](results.json) · [All selections](choices.csv)
