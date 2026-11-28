# Choosing the candidate with the lowest estimated surface error

For each of 244 targets, the decoder compared the four surfaces proposed from known movies and weighted their pairwise distances by the target's EEG movie scores. This changed 49 choices relative to returning the top-scoring movie. Exchanging the EEG changed the choice in 366 of 732 possible exchanges.

| Primary comparison | Surface error reduction, % (99% category interval) |
|---|---:|
| Versus exchanged EEG under the same decision rule | 2.88 [0.68, 5.79] |
| Versus the top-scoring EEG movie | −0.58 [−4.17, 2.44] |
| Versus the same rule with uniform movie weights | 1.11 [−2.57, 5.08] |
| Versus unchanged category shape | 1.10 [−2.04, 4.27] |
| Versus the EEG-weighted coordinate blend | −0.80 [−2.66, 0.86] |

The correct recording improved correspondence relative to exchange, including on the second grading sample (2.88%). The four-comparison promotion gate was missed. A larger swap advantage can coexist with higher matched error: the wrong recording can cause more damage under a more discrete decoder. The direct matched comparison with the existing blend remains uncertain. Proposal-to-proposal distances are proxies for costs against actual target meshes. No target mesh was used to choose an action. This reuses the same calibrated viewers, categories and objects as the blend study.

[Protocol](PROTOCOL.md) · [Per-target decisions and losses](costs.csv) · [Both grading samples](results.json)
