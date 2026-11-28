# An outline match did not reliably select a useful stretch

Across 122 second-panel objects in 61 same-category pairs, choosing a stretch from the actual movie outlines increased average surface error by 3.35% relative to the unchanged five-object category shape. Exchanging the chosen stretches increased error further on average, but the paired interval spanned zero. Both samples missed the locked promotion criterion.

| Second-panel comparison | Relative reduction in surface error | 99% category interval |
|---|---:|---:|
| Movie-selected edit versus unchanged | −3.35% | −8.54 to +0.61% |
| Movie-selected edit versus exchanged edits | +3.57% | −5.15 to +10.34% |
| Movie-selected edit versus archived learned silhouette edit | −8.62% | −14.70 to −3.48% |
| Edit selected from projected true clouds versus unchanged¹ | +2.97% | −0.37 to +6.32% |
| Best edit selected using true surface error versus unchanged¹ | +5.21% | +2.75 to +8.13% |

¹ These two controls use target geometry unavailable at inference. They are reported on the second, disjoint point sample. The best-edit selector uses the primary point sample to choose a single action for the pair. This tests stability across samples of the same meshes, not across new objects.

All 488 baseline scores matched the archived ledger. No second-panel movie views needed substitution. One original-panel view used the existing same-movie replacement rule. On the original panel the movie edit also missed unchanged (−1.06%, interval −6.55 to +2.84%). The older learned silhouette model uses both sibling movies and adjusts the widths of different height bands. It remains a useful positive control on the second panel, with a previously measured 4.84% gain over unchanged. These two pipelines differ in both the decision and the available edits, so their comparison cannot isolate the contribution of the camera or of learning.

**Decision.** The five-action bank contains useful edits for these pairs. A match to coarse movie outlines did not reliably tell the decoder which one to apply. Keep the learned silhouette model for downstream comparisons and retain the fixed camera for coarse movie-to-shape identification. This result gives no reason to fit EEG to this outline-based action selector.

[Protocol](PROTOCOL.md) · [Object costs and actions](costs.csv) · [All scores](results.json) · [Earlier learned silhouette model](../../../height_profiles/movies/PROTOCOL.md)

Run from the project root with `.venv/bin/python benchmark/aspect/projection/surface/score.py`.
