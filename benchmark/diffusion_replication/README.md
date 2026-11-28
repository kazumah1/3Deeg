# Does EEG improve the shape of a second set of objects?

**The locked diffusion replication missed its primary decision rule.** On 122 second-panel objects (61 same-category pairs), the correct EEG improved the paired category-average edit by 3.29% relative to reversing the EEG assignments, with a 99% category interval from −2.39% to +8.99%. Relative to leaving the category average unchanged, the EEG edit increased mean error by 0.86%. The original comparison panel retained evidence of a swap effect under this same refitted decoder.

| Primary point sample, reduction in symmetric squared Chamfer | Original 122 objects (99% interval) | Second 122 objects (99% interval) |
|---|---:|---:|
| Correct EEG versus same-category reversed EEG | +7.10% (+1.80, +13.64) | +3.29% (−2.39, +8.99) |
| Correct EEG versus unchanged learned average | +1.75% (−0.88, +4.81) | −0.86% (−4.11, +1.92) |
| Correct EEG versus schedule-only input | +1.73% (−0.89, +4.76) | −0.85% (−4.22, +2.04) |
| Actual movie versus unchanged average | +2.21% (+0.21, +4.19) | +1.45% (−3.83, +6.02) |
| Actual movie versus reversed same-category movie | +5.49% (+1.95, +9.51) | +4.83% (−4.08, +12.89) |

The original-to-second difference in absolute swap benefit was +0.00213 squared normalized-distance units (99% interval −0.00141 to +0.00575). The observed estimates differ, but this direct comparison leaves uncertainty about a real panel difference. A disjoint second sample of each target's surface gave +3.29% versus swapped EEG and −0.88% versus unchanged on the second panel. The prespecified 58-category near-duplicate sensitivity and four-coordinate EEG secondary readout also missed their respective usefulness criteria. The latter stayed within its registered two-percent tolerance of full-output error.

## What this changes

- On the original subset the correct recording helped identify the direction to edit a known-category shape. In the historical ordinary adjusted-medoid pipeline the original 144 objects gave +10.17% against swapped EEG. The matching ordinary-medoid secondary comparison with the refit gave +6.93% (+1.85, +13.52) on the original subset and +3.23% (−1.95, +8.34) on the second panel. Different subject and object budgets apply.
- The movie-conditioned diffusion path also missed its two controls on the second panel. That leaves the movie representation, its conversion to a surface, recording quality, and sampling uncertainty as competing explanations. The unchanged average was a strong competitor for this output rule. A 99% interval for the second-panel EEG improvement over that average extends up to +1.92%.
- Earlier, measured video outlines improved on the very same unchanged shape by +8.06% on this panel (99% interval +1.47 to +15.34). All 244 baseline object costs matched within 1.2e-16 across the studies. In a retrospective direct comparison, silhouette edits reduced error by 6.71% relative to movie-conditioned diffusion on the second panel (−0.86 to +14.00%) and 9.28% on the original panel (+1.74 to +17.54%). Distinct pipelines extracted different visual inputs and applied different edits. The second-panel head-to-head interval includes zero. [Visual comparison protocol](VISUAL-COMPARISON.md) · [Results](visual-comparison.json)
- Rebuilding the surfaces independently with the archived weights' forecasts recovered 1,464 registered EEG, reverse and average costs to within 5.6e-17. On the second panel, 56/122 objects beat both controls. Both directional error changes relative to unchanged were small and unfavorable on average, with intervals spanning zero. [Directional protocol](DIRECTIONAL-PROTOCOL.md) · [Decomposition](directions.json)

## Which objects and people are covered?

The denoiser was initialized randomly and trained only on 305 fitting meshes and their real movie embeddings. The 61 validation objects were available for calibrating the upstream EEG readouts. The 244 comparison objects were excluded from denoiser fitting. Each evaluated object used two observations per viewer across ten calibrated viewers. The decoder received the true category for its starting surface and both same-category candidates for the signed edit. The test concerns these viewers and known categories. Earlier model development had used both object panels in other experiments. Broadly pretrained visual features may have upstream exposure to similar objects.

One seed-zero checkpoint generated five fixed-noise draws with 100 DDIM steps per draw. The two surface samples grade the same objects. The bootstrap resamples 61 categories, after averaging over the two objects in each. Neither the number of point samples nor the number of viewers is an independent replication count here. The final training history and checkpoint digest are in [training.json](training.json). [Frozen method and decision rule](PROTOCOL.md)

**Compute.** Modal reported $3.0431 of metered app usage against the $7.56 estimate. The workspace monthly billing summary showed $0.00 billed after credits and allowances. The app stopped with zero active tasks.

## Reproduce

Run these commands from the project root with NumPy installed. The compact score ledger needs no raw recordings, weights or cloud access.

```sh
python benchmark/diffusion_replication/replay.py --check benchmark/diffusion_replication/results.json
python benchmark/diffusion_replication/compare_visual.py
```

To independently reconstruct the 1,464 costs from the actual saved forecast clouds and meshes, use the project environment with NumPy and SciPy. The local `runs/` and `data/` inputs are required. The program rejects mismatched identities or costs and saves directional costs and counts.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python benchmark/diffusion_replication/directions.py --run runs/diffusion-replication/approved-20261127 --output runs/diffusion-directional-replay
```

[Primary numbers](results.json) · [Object costs](object-scores.csv) · [58-category sensitivity](geometry-sensitivity.json) · [Four-coordinate result](compact-results.json) · [Research overview](../../docs/eeg-followup/index.html)

[Pair-level agreement](PAIR-AGREEMENT.md) checks whether pairs that benefit most from the silhouette assignment also benefit most from the EEG assignment. The second-panel correlation was +0.32 with a 99% interval spanning zero.

[Cross-viewer confidence test](viewer_agreement/PROTOCOL.md) checks a deployable decision under the ten-viewer paired input budget. Selecting edits by viewer agreement missed the unchanged and matched-random controls.
