# Do silhouettes and EEG succeed on the same pairs?

Retrospective diagnostic, specified after seeing panel means but before joining the two sets of swap benefits. For each category and panel, average the two objects' costs. Compute (reversed minus correct) divided by unchanged category-average cost separately for the archived outline, EEG diffusion, movie diffusion and schedule diffusion. Within each panel compute Spearman correlation of each diffusion benefit with the outline benefit, and count how often both sources favor the correct assignment. Keep all 61 pairs, including detrimental edits. Report 99% percentile intervals from 10,000 paired category resamples, seed 261136. A positive lower bound for second-panel EEG would support agreement in pair difficulty across these two methods. This does not test whether their edit vectors point in the same direction, or establish the cause of agreement. No model selection follows from individual categories.

## Outcome

On the second panel, outlines favored the correct assignment in 47/61 pairs, EEG in 29/61, and both in 25/61. The rank correlation of their relative benefits was +0.319 (99% interval −0.058 to +0.624). On the original panel it was +0.289 (−0.032 to +0.568). Movie diffusion had correlations of +0.153 and +0.158 respectively, and schedule-only diffusion −0.083 and +0.091. All six intervals include zero. These data leave the degree of shared pair difficulty unresolved. A gate using actual target silhouettes would also need privileged stimulus access.

Run `.venv/bin/python benchmark/diffusion_replication/pair_agreement.py` from the project root to reproduce [all counts and intervals](pair-agreement.json).
