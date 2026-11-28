# Paired EEG assignment after balancing release order

The locked metadata selection was feasible for all 61 categories. In every balanced pair exactly five of ten viewers had the first sibling earlier in the release rows; the other five had it later. Relative to the closest-row selection at identical observation budget, balancing changed 165/610 viewer-level occurrence combinations across 52 categories and changed nine pooled movie assignments. Mean separation rose from 172 to 222 release rows. Release rows are a proxy for timing and do not establish acquisition timestamps.

| Primary comparison | Estimate | Paired 99% category interval |
|---|---:|---:|
| Balanced EEG assignment accuracy | 39/61 (63.9%) | 47.5–78.7% |
| Nearest-row EEG accuracy | 42/61 (68.9%) | 52.5–83.6% |
| Schedule on the balanced rows | 29/61 (47.5%) | 31.1–63.9% |
| Balanced EEG minus schedule | +16.4 points | −6.6 to +39.3 |
| Balanced EEG minus nearest EEG | −4.9 points | −18.0 to +8.2 |
| Balanced EEG surface gain versus unchanged | +2.31% | −2.65 to +6.97% |
| Balanced EEG surface gain versus schedule | +4.88% | −3.27 to +13.17% |

All comparisons use one occurrence per object per viewer, both candidate movie embeddings and a hard paired assignment. The 42/61 nearest-row result is an exploratory positive object-assignment observation under that selection rule. It did not establish an accuracy difference from the balanced selection. Balancing changed release separation and recording choice as well as order. Counts were balanced across viewers, while the archived EEG readout has unequal stream/viewer weights. Neither this manipulation nor schedule modeling isolates a physiological effect.

The balanced arm missed the prespecified criteria for identity and surface error. This limits the case for order-robust generalization without identifying recording order as the cause of prior results. The two-repeat archived EEG and schedule directions reproduced for all 61 categories. An independently randomized recording with trial logs remains the clean test.

[Locked protocol](PROTOCOL.md) · [Occurrence selections](rows.csv) · [Pair scores](scores.csv) · [Both surface samples](results.json)
