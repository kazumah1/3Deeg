# Object-specific visual edits transferred; the incremental alignment advantage remained uncertain

Predicting widths from the aligned ten-frame silhouettes reduced second-panel error by 4.75% versus returning the category shape unchanged and 13.05% versus exchanging the sibling edits. Each category was omitted from optical mapping training, while five known-category meshes supplied its starting shape. No target surface entered prediction.

| Aligned model versus | Primary reduction in surface error | Paired 99% category interval |
|---|---:|---:|
| Unchanged shape | 4.75% | 1.13 to 8.62% |
| Exchanged predictions | 13.05% | 5.03 to 20.99% |
| One first frame | 1.90% | −0.47 to 4.51% |
| Object-specific circular shifts, average over eight assignments | 2.64% | −0.20 to 5.78% |
| Random interior order with both endpoints retained | 1.13% | −1.06 to 3.64% |

All eight circular-shift assignments favored alignment in their mean estimates (1.72–3.67%). They perturb the same data and do not provide eight independent replications. On disjoint grading points the advantage over shifts was 2.61% and over the first frame 1.89%. The primary criterion missed both comparisons. On the original panel the corresponding primary gains were 3.42% and 3.09%, each with a positive lower bound. This is contextual evidence from previously examined objects in the same acquisition.

**Symposium interpretation.** The visual pipeline improves object-specific surface accuracy even when the mapping learns from other categories. Alignment is a plausible contributing factor with favorable estimates on both panels, but the second-panel results do not establish how much timing alone adds over a single frame or over unaligned multiview measurements. Category support, both target movies, surface representation and acquisition remain relevant conditions.

All 488 previously archived object-by-sample costs for the unedited shape and the full-training optical model replayed within 1e-8. [Frozen design](PROTOCOL.md) · [Object scores](costs.csv) · [Both panels and grading samples](results.json)
