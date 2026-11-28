# True assignments were better than most random assignments in aggregate

Each category supplies four targets and four EEG-derived surfaces. We used every surface exactly once per assignment, held each target fixed, and compared the true mapping with the mean loss of all 24 possible mappings. For the whole panel, one simulation draw independently picks one mapping per category and averages over the 61 categories.

| Primary grading points | All 24 mappings per category | Four panel-preserving mappings |
|---|---:|---:|
| Surface error reduction versus mean random mapping | 1.49% | 1.02% |
| Whole-panel draws equal to or better than true mapping, out of 100,000 | 105 | 1,599 |
| Categories where true mapping minimized surface error | 1/61 | 15/61 |

A random mapping can keep some records correctly assigned. This explains the smaller gain than the 1.98% versus exclusively wrong donors. The true mapping was rarely the surface-error optimum among all 24 arrangements in any one category, even though it accumulated a lower mean error than most random arrangements across categories. Target movies can propose imperfect shapes, and surface loss also reflects which mistakes are costly. The second point sample produced 102 and 1,615 draws as good as the truth, respectively. It reuses the same EEG and objects.

These tail counts describe the chosen reference distributions conditional on this acquisition. Recorded identities were not independently randomized among the four labels by this analysis. Schedule structure and shared movie or shape cues can affect the apparent mapping advantage. The restricted comparison illustrates sensitivity to which mappings are allowed.

The 1,952 target–donor losses reproduce both archived matched and mean wrong-donor scores for all targets and both point samples. To reproduce the comparison with Python and NumPy, place [replay.py](replay.py) next to [costs.csv](costs.csv) and run the script. [Protocol](PROTOCOL.md) · [Numerical output](results.json)
