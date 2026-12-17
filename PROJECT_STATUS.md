# Where this project stands · December 16, 2026

**The existing recordings have been used up for positive claims.** The one planned confirmation on objects
kept out of fitting missed. What remains publishable is a critical evaluation of EEG-to-3D decoding. That paper needs a second dataset
or a second published model, not more analysis of these 12 people.

## New in this update (no model was trained)

### 1. Most of the best-test-epoch gain is luck

72 saved Neuro-3D encoder runs, 72-way top-1, chance 1.39%. An epoch was picked on one set of runs and scored on another.

| epoch chosen by | real labels | shuffled labels |
|---|---|---|
| best test epoch of the same run | 5.24% | 3.62% |
| best epoch for the other 11 people | 3.12% | 1.50% |
| best epoch for the same person's other seed | 2.63% | 1.39% |
| average over all epochs (no selection) | 2.35% | 1.50% |
| lowest validation NLL | 1.97% | 1.24% |

- With shuffled labels the best epoch does not carry over to other runs, so that gain is chance.
- With real labels about 45% of the gain carries over to other people. A better stopping time is worth something;
  the rest belongs to the individual run.
- Real labels beat shuffled ones with no epoch selection at all: +0.85 points, 95% CI +0.11 to +1.65. The last-20-epoch
  and final-epoch comparisons are positive with intervals that include zero.
- The other-people and other-seed rows still read test scores on the same 144 objects. They are diagnostics, not accuracies to report.

[All selection rules](benchmark/epoch_selection/audit_selection.md) · [Transfer test](benchmark/epoch_selection/transfer.md)

### 2. Chamfer error follows EEG use only loosely

31 decoders, each with at least five shuffled-label twins, on the same 144 objects.

- Lower error goes with better identification of the viewed object (Spearman +0.74).
- One shuffled-label decoder has a lower mean Chamfer error (0.0770) than 11 of the 31 real decoders. All 11 identify
  the viewed object better than it does. Four of the 11 gaps have 95% intervals that exclude zero.
- The Neuro-3D encoder feeding our decoder scores 0.075 to 0.080 for five people, about the same as that shuffled decoder.
- A Chamfer score should therefore be reported with a shuffled-EEG twin of the same decoder.

This is a retrospective comparison on objects examined many times before. [Table](benchmark/chamfer_vs_eeg/results.md)

## Claims that should not be revived

| claim | status |
|---|---|
| Correct EEG improves the shape of an individual object (diffusion) | Missed on 122 objects kept out of fitting (seen in earlier experiments): +3.29% against swapped EEG, 99% CI −2.39 to +8.99, and 0.86% worse than leaving the category average alone. Run November 27. |
| It works for categories left out of fitting | +0.04%, 99% CI −1.11 to +1.19 on 40 objects. |
| A retrained shared encoder fixes it | 33 of 61 pairs on each panel; every primary interval crosses zero. |

Notes that call the fresh-object diffusion test "open" predate that run. Details are in `benchmark/diffusion_replication/README.md`
and `docs/eeg-followup/` on branch `codex/hf-packed-data`.

## Claims that still stand

- EEG pooled over 12 people identifies the viewed object's CLIP vector well: 0.96 pairwise accuracy, category top-1 22% of 72
  (`SYMPOSIUM_RESULTS.md`, sections 3 to 5; original 144 test objects).
- With the category and four candidate movies supplied, the correct EEG lowers shape error by 1.98% against exchanged EEG,
  99% CI +0.55 to +3.77, on 244 objects. The gain over leaving the category shape alone is uncertain.

## What has already been published by others

- [GALA](https://arxiv.org/abs/2611.24206) (November 2026) reports that choosing the checkpoint on the test subject raises
  ATM's THINGS-EEG2 accuracy by 3.6 points.
- [EVD-Bench](https://arxiv.org/abs/2611.30061) (November 2026) benchmarks 13 EEG-to-image systems with shuffled, mismatched
  and zero EEG controls.
- [Mind2Cloud](https://arxiv.org/abs/2609.13991) (September 2026) is a newer EEG-3D model. It reports lower Chamfer error than
  Neuro-3D, with average 2-way accuracy of 50.8% to 52.9% for the two models (chance is 50%).

Test-set epoch selection is therefore not new for EEG-to-image work. A brief search found no such audit for EEG-to-3D.
It was not a systematic review.

## If you write the paper

Claim: current EEG-to-3D scores can improve without better use of the EEG. Evidence in hand: the epoch audit, the shuffled
twins, random training shapes beating the published best-of-5 metrics (`SYMPOSIUM_RESULTS.md`, section 2), and the missed
confirmation.

The missing piece is independent evidence, by either route:

1. Run the same controls on a second released EEG-to-3D model. This needs GPU time and the authors' code.
2. Repeat on MindSpace3D. No public download was found, so it needs a request to the MIT authors.

Without one of these, a workshop or reproducibility venue is a better fit than the ICML main track.

## Reproduce

```sh
python benchmark/epoch_selection/audit_selection.py 3deeg-audit-runs
python benchmark/epoch_selection/transfer.py 3deeg-audit-runs --out transfer
python benchmark/chamfer_vs_eeg/analyze.py 3deeg-runs --out chamfer
```

Both input folders are in the private dataset `kazumah/3deeg-packed`: `research-runs/2026-12-16/audit-runs.tar`, and
`research-runs/2026-12-13/records.tar`.
