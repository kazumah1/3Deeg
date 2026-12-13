# EEG → 3D on Neuro-3D / EEG-3D: results record

Updated 2026-11-18. Dataset: [Neuro-3D / EEG-3D](https://huggingface.co/datasets/guozq21/neuro-3D), 72 categories × 10 objects,
12 participants. Split "ours": train variants 00–06, validation 07, test 08–09 (144 objects; 72 within-category sibling pairs).
Every number below is on the test objects with the model, epoch, window or regularisation chosen on validation unless
the row says otherwise. Run outputs live under `$N3D_RUNS` (local `~/3deeg-runs`, Modal volume `n3d-runs`).

## Headline (2026-11-18)

**EEG → 3D shape, 12 participants, unseen objects** (best readout: one ridge per participant × EEG stream, trained on
single trials, averaged with weights from train-only reliability; CLIP-conditioned diffusion decoder; 10 shuffled-EEG
nulls, all beaten on every metric):

| | CD ↓ | rank of true object /144 ↓ | top-5 | within-category 2AFC | across-category 2AFC |
|---|---|---|---|---|---|
| FiLM decoder | 0.0640 | 39.2 | 18.2% | 0.647 | 0.742 |
| concat decoder | 0.0651 | 40.2 | 16.5% | 0.644 | 0.733 |
| selection-free variant (val picks nothing) | 0.0674 | 43.9 | 13.8% | 0.649 | 0.694 |
| equal-weight grand-average ensemble (prior best) | 0.0788 | 55.5 | 12.6% | 0.603 | 0.600 |
| chance / nulls | ≈ 0.10–0.11 | 72.5 | 3.5% | 0.50 | 0.50 |

**20 nulls for the FiLM headline** (10 more shuffled-target readouts, `late_fusion.py --perm-start 10`; the rerun's real
readout reproduces test 2AFC 0.957 vs 0.959). Beats all 20 on every metric, p = .048: rank 39.2 vs 73.1±2.9
(z −11.5), top-5 0.182 vs 0.032 (z +9.9), CD 0.0640 vs 0.111 (z −10.2), across 0.742 (z +9.1), within 0.647 (z +5.2).

**100 nulls** (80 more shuffled-target readouts, `runs/nulls100_chain.sh`, `--perm-start 20`). Beats all 100 on every
metric, p = .0099 (the floor for 100): rank 39.2 vs 71.9±3.3 (z −9.9, best null 63.9), top-5 0.182 vs 0.034
(z +10.4, best null 0.076), CD 0.0640 vs 0.110 (z −7.8, best null 0.095), F 0.115 vs 0.070 (z +12.6), across 0.742
(z +9.1), within 0.647 vs 0.495 (z +4.5, best null 0.596).

**Replicates across decoder training seeds.** The same readout through independently trained second-seed decoders
(`bench_clip_pn_film_s1`, `bench_clip_pn_concat_s1`; 10 nulls each, beaten on every metric):

| decoder | CD | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|
| FiLM seed 0 / seed 1 | 0.0640 / 0.0685 | 39.2 / 40.5 | 0.182 / 0.178 | 0.647 / 0.646 | 0.742 / 0.724 |
| concat seed 0 / seed 1 | 0.0651 / 0.0652 | 40.2 / 41.3 | 0.165 / 0.178 | 0.644 / 0.663 | 0.733 / 0.722 |

All four decoders land at rank 39–41 and top-5 16.5–18%. The headline is not one lucky training run.

Uncertainty (bootstrap over the 72 test categories, 10k resamples; concat decoder, per-object ranks from 512-point
Chamfer, 5 samples): mean rank 39.6 [33.1, 46.5] vs prior best 54.9 [47.9, 62.6]. Paired improvement +15.2 ranks
[8.7, 21.7]; 65% of objects improve. Top-5 0.174 vs 0.111, difference +0.062 [0.000, 0.132]. Chance (72.5) and the
null means (71.1–73.8) sit far outside the best result's interval.

What carries the story (details in section 5):
1. **Readout tuning on the grand average plateaus** at rank ≈ 55: ridge, contrastive, ensembles, retrieval and direct
   classification all land there.
2. **Fusion is the bottleneck.** Averaging EEG across people discards information. Per-person decoders, averaged with
   reliability weights, lift CLIP 2AFC 0.84 → 0.96 and category top-1 8% → 22% (72-way). Unsupervised alignment of
   participants does not recover this, and equal weights lose most of it.
3. **Not tuning.** The selection-free bank loses only ≈ 0.006 2AFC versus the val-picked configuration. Two decoders
   replicate the gain.
4. **Data, not models, is the next lever.** Accuracy grows linearly with participants (no saturation at 12) and is
   still rising with labelled objects per person.
5. **Honest baselines.** Chance is object-dependent (null ranks follow shape typicality, ρ = 0.89), and EEG helps most
   on atypical shapes. Retrieval matches generation in identity at the old operating point; the decoder's own
   contribution is fidelity (much lower CD).

## 1. The published EEG number is mostly model selection

Neuro-3D encoder retrained (`n3d.audit`), 12 participants × 2 seeds, 72-way category top-1:

| epoch chosen by | real labels | shuffled training labels |
|---|---|---|
| validation | **1.97%** | 1.24% |
| best test epoch, our split | 5.24% | **3.62%** |
| best test epoch, paper split | 5.58% | – |
| reported by Neuro-3D | 5.91% | – |
| chance | 1.39% | 1.39% |

Pooling all 12 participants into one encoder: 2.6% / 2.5% (validation picks epoch 8 of 200 both seeds); no better than
a linear readout (top-5 11% vs ridge 12%).

## 2. The decoder is not the bottleneck

CLIP-conditioned diffusion decoders (true CLIP input), test mean squared Chamfer (`n3d.sweep`, `n3d.aggregate`):
1.4M-parameter PointNet concat 0.0395, xattn 0.0408, FiLM 0.0424; Neuro-3D's PVCNN FiLM 0.0556, concat 0.0710.
Floors: category medoid 0.0588, one fixed shape 0.0896. The paper's best-of-5 N-way classifier metrics are beaten by
random training shapes (no information): 2-way 0.825, 10-way top-3 0.765 vs paper 0.721 / 0.576.

## 3. What the EEG carries (linear ridge, `n3d.attr_probe`)

Static-image window 300–500 ms epoch time (chosen on validation; the evoked response starts ~320 ms epoch time, so this
is ~0–180 ms after onset). Pairwise 2AFC on CLIP space unless noted; permutation nulls at the object level with the same
permutation for every participant; FWER = max-statistic across windows.

| 12 participants | per participant (mean) | grand average | p |
|---|---|---|---|
| CLIP, all pairs | 0.657 | **0.842** | <.001 |
| CLIP, same category | 0.602 | 0.667 | <.001 / .005 |
| CLIP, same category & same colour | 0.604 | 0.639 | <.001 / .07 |
| 3D shape (D2), different categories | 0.571 | 0.693 | <.001 |
| 3D shape (D2), same category | 0.542 | 0.639 | .011 / .021 (unstable across windows/pooling) |
| bbox geometry, mean r | 0.129 | 0.334 | <.001 |

- **Replication.** Analysis fixed on sub01–05, tested on sub06–12 alone: CLIP between/within (incl. same-colour,
  per participant) replicate with smaller effects; within-category D2 does not.
- **Time course.** CLIP decoding FWER-significant 300–900 ms (static) and across most of the 6 s rotation (video).
  Temporal generalization: a changing code 300–500 ms then a sustained one ~550–850 ms (`figs/tempgen_*_12.png`).
- **RSA.** Only CLIP explains unique EEG similarity after controlling category, colour, silhouette and D2
  (partial ρ 0.028, p .006; FWER-significant at 700 ms).
- **Within-category scan** (3 poolings × windows, `attr_probe within`): CLIP within-category incl. same-colour siblings
  survives FWER everywhere; D2 and rendered silhouettes never do consistently.
- **Same-category shape selection** (true category given, pick 1 of 7 candidates): EEG pick = sibling-swap control,
  both worse than the category medoid, with CLIP- or D2-based ranking.
- **Streams.** Video alone 0.758 (no within-category CLIP signal); static + video 0.856.
- **Superordinate distinctions** (hand labels from category names, ridge to the binary label, AUC, 500 permutations,
  grand / per participant): natural vs man-made 0.740 / 0.564, furniture 0.709 / 0.551, animate 0.694 / 0.598
  (all p ≤ .02); vehicles 0.642 (p .08) / 0.612 (p .002); face- or body-shaped artefacts (mascot, snowman,
  teddy bear; 6 test objects) 0.831 / 0.599. Over time (grand, max-stat FWER, `figs/superordinate_time_12.png`):
  animacy and natural/man-made first significant at 436 ms epoch time (~115 ms after the evoked onset); animacy
  keeps rising to AUC 0.85 at 676 ms and stays significant to 868 ms; natural peaks earlier (0.80 at 484 ms);
  furniture does not survive FWER.

## 4. Data, not models, limits decoding

- **Scaling.** CLIP 2AFC rises with EEG trials averaged per object: 0.58 at 1 trial → 0.842 at 48 (12 participants ×
  4 repeats), not saturated; refit ceiling ≈ 0.94. A prediction locked before downloading sub06–12
  (`scaling_prediction_12.json`) said 0.851 at 48 trials; observed 0.842. Random subsets fall below the prediction
  because sub01–05 are above-average participants.
- **Participants differ** (single-participant 2AFC 0.52–0.91; sub03 best), not explained by raw repeat reliability.
- **Unseen participant** (train on 11, test on the 12th): 0.596 (p .005) vs own-data 0.657; within-category
  information does not transfer.
- **Contrastive encoder** (per-participant adapters, InfoNCE to CLIP, `n3d.contrastive_probe`): 12 participants
  0.830 ± 0.013 overall (ridge 0.842), within category 0.722 (ridge 0.667), same-colour 0.759 (ridge 0.639);
  nulls 0.46–0.53. To D2 instead of CLIP: within 0.588 vs nulls 0.52 (weak).
- **Eye movements.** Decoding is spread over many channels (29/64 > 0.6 alone); dropping the 8 highest-variance
  channels: 0.842 → 0.834. No montage is distributed, so this is reassuring, not conclusive.

## 5. EEG → point clouds

Same CLIP-trained PointNet decoder, conditioned on EEG-decoded CLIP (12 participants, unnormalised ridge):
mean Chamfer **0.0702** vs 56 shuffled-label draws 0.0774 ± 0.0026 (best 0.0747), F@0.02 0.103 vs 0.089
(best 0.091); real beats every draw, p = 1/57 = .018 for both; category top-1 1.9% (chance 1.4%). Replicated with the FiLM decoder: 0.0727 vs
0.0807 ± 0.0037 (best 0.0772), F@0.02 0.081 vs 0.070, again beating all 20 draws (p = .048). The EEG moves shapes toward the right coarse geometry
without recovering identity. Other pipelines are worse: Neuro-3D encoder → decoder 0.078; classify-then-generate
0.13 (best-of-5 0.054); per-dimension CLIP matching 0.086; decoders trained on decoded (noisy) CLIP 0.088–0.110
(each beats its own shuffled twin).

**Better encoder ≠ better shapes.** Contrastive-encoder embeddings (test 2AFC 0.841, within 0.736, same-colour 0.806),
rescaled to the ridge predictions' spread, through the same concat decoder: CD 0.0728 vs 20 shuffled-target encoders
0.0801 ± 0.0021 (p = .048), F@0.02 0.090 vs 0.086 (p .10); within-category generated-shape 2AFC 0.558 (p .14; ridge
0.533). Above its null, but not better than ridge (0.0702): within-category gains in CLIP space do not survive the
decoder.

**What would it take? (`attr_probe oracle`).** True test CLIP mixed with structured noise (random combinations of
training-object deviations), spread matched to the ridge predictions, same decoder:

| ρ (true share) | 0 | .10 | .15 | .20 | .25 | .30 | .45 | .60 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| CLIP 2AFC | .48 | .75 | .85 | .92 | .96 | .98 | 1.0 | 1.0 | 1.0 |
| mean Chamfer | .0813 | .0782 | .0766 | .0749 | .0733 | .0716 | .0665 | .0614 | .0485 |
| generated within-cat 2AFC | .52 | .53 | .53 | .53 | .53 | .53 | .54 | .53 | .58 |
| generated across-cat 2AFC | .49 | .51 | .52 | .53 | .54 | .55 | .58 | .63 | .74 |

- Real EEG (2AFC 0.842, global r with truth 0.15 ≈ ρ .15) gives Chamfer 0.0702, as good as ρ ≈ .35, i.e. better
  than random noise at 2× its decoding accuracy. Its errors are benign: ridge recovers the top CLIP principal axes
  (PC1–5 mean r 0.34, PC5–20 0.12, PC50+ ≈ 0) — the coarse axes the decoder uses for geometry.
- Even a perfect CLIP direction at the ridge's (shrunk, 2.65× smaller) spread yields within-category generated
  2AFC only 0.58 and Chamfer 0.0485 vs 0.0395 at full scale: generation identity needs both near-perfect decoding
  and full-magnitude vectors. Pairwise CLIP decoding saturates (ρ .3) long before generated shapes become
  identifiable.

**Post-processing ridge predictions** (same concat decoder, 4 shuffled-label nulls per variant, `~/3deeg-runs/post12`):

| variant | CD | F@.02 | gen within-cat | gen across-cat | null CD |
|---|---|---|---|---|---|
| ridge as is | **0.0702** | **0.103** | 0.533 | 0.578 | 0.0770 |
| gain ×1.5 | 0.0724 | 0.100 | 0.557 | 0.600 | 0.0797 |
| gain ×2 | 0.0761 | 0.096 | 0.557 | 0.606 | 0.0827 |
| gain ×2.65 (true spread) | 0.0823 | 0.091 | 0.569 | 0.603 | 0.0869 |
| top 5 PCs | 0.0738 | 0.092 | 0.475 | 0.512 | 0.0756 |
| top 20 PCs | 0.0713 | 0.101 | 0.501 | 0.568 | 0.0773 |
| top 50 PCs | 0.0710 | 0.102 | 0.490 | 0.561 | 0.0775 |

Shrinkage helps mean Chamfer (regression toward the average shape); un-shrinking trades mean Chamfer for identity.
Top-5-PC predictions keep coarse shape (CD below null) but lose identity entirely, so object-specific information
sits beyond the first 5 axes.

**Confirmed: un-shrunk EEG predictions generate identifiable objects.** Ridge predictions rescaled to the true CLIP
spread (×2.65; from train spread it would be ×2.67, same up to 0.6%), 20 shuffled-label nulls given the same rescaling:

| decoder | gen. mean rank /144 | inst. top-5 | within-cat 2AFC | across-cat 2AFC | mean CD |
|---|---|---|---|---|---|
| concat, real | **55.8** | **0.085** | **0.569** | **0.603** | 0.0823 |
| concat, 20 nulls | 72.2 ± 2.1 | 0.039 ± 0.010 | 0.509 ± 0.023 | 0.508 ± 0.014 | 0.0852 ± 0.010 |
| FiLM, real | **53.3** | **0.101** | **0.556** | **0.621** | 0.0860 |
| FiLM, 10 nulls | 71.6 ± 2.1 | 0.037 ± 0.010 | 0.513 ± 0.020 | 0.517 ± 0.015 | 0.0909 ± 0.012 |

Real beats every null on every identity metric with both decoders (p = 1/21 = .048 concat, 1/11 = .091 FiLM;
z ≈ 7.7 for mean rank, 2.6 / 2.1 for within-category). Each generated cloud is matched against all 144 test objects
by Chamfer distance: the EEG-generated shape is nearer its own object than chance, including its same-category
sibling. Mean Chamfer is not better than null at this scale; the shrunk version is. One knob trades "looks like the
average right-ish shape" for "is the specific object".

Contrastive-encoder embeddings at true spread (20 matched nulls): within-category 0.575 vs 0.499 ± 0.023 (z 3.3,
beats all 20), across-category 0.542 vs 0.500, mean rank 65.8 vs 72.7 (beats all 20), top-5 0.060 (p .14). Better
than ridge within category, worse across: the two readouts carry complementary information. Ridge + contrastive
ensemble (average of standardized predictions) decodes CLIP at 2AFC 0.886 (within 0.722), the best readout so far;
and its generated shapes beat all 20 matched null ensembles on **every** metric:

| ridge + contrastive ensemble, true spread, concat decoder | real | 20 nulls | z |
|---|---|---|---|
| mean Chamfer | **0.0788** | 0.1008 ± 0.0060 | 3.7 |
| F@0.02 | **0.086** | 0.071 ± 0.004 | 3.9 |
| rank of own object /144 | **55.5** | 72.8 ± 2.9 | 5.8 |
| instance top-5 (chance 0.035) | **0.126** | 0.036 ± 0.015 | 6.1 |
| within-category 2AFC | **0.603** | 0.512 ± 0.030 | 3.1 |
| across-category 2AFC | **0.600** | 0.498 ± 0.025 | 4.1 |

Equal weights, no tuning; nulls ensemble the shuffled-label ridge and shuffled-target contrastive models of the
same draw. FiLM-decoder replication (10 nulls): CD 0.0781 vs 0.1053 ± 0.0037, F 0.099 vs 0.072, mean rank 50.9 vs
71.4 ± 2.6 (z ≈ 8), top-5 0.144 vs 0.043, across-category 0.646 vs 0.515 — all beat every null (p = 1/11);
within-category 0.589 vs 0.515 ± 0.042 (beats 9/10).

**Is it just orientation?** The gallery (`figs/gen_ensemble_12.png`, `scripts/ens_gallery.py`) shows generated
shapes matching each object's pose (upright vs lying sibling). Re-scored with Chamfer minimised over the 24
axis-aligned rotations and with per-cloud scale normalisation (`scripts/rotinv_identify.py`, sample 0, 5 nulls):

| scoring | mean rank real / null | within-cat real / null | across-cat real / null |
|---|---|---|---|
| plain | 55.2 / 72.3 ± 2.8 | 0.569 / 0.515 ± 0.037 | 0.621 / 0.501 ± 0.019 |
| rotation-invariant | 56.9 / 71.7 ± 2.2 | 0.562 / 0.500 ± 0.026 | 0.609 / 0.506 ± 0.015 |
| rotation- and scale-invariant | 58.8 / 72.5 ± 2.3 | 0.562 / 0.496 ± 0.024 | 0.596 / 0.500 ± 0.017 |

Real beats all 5 nulls in every cell. Pose and size contribute a little; most of the identity is shape.

**More EEG → more identifiable shapes.** Ridge (grand average, 300–500 ms) on participant subsets, rescaled to
the training CLIP spread, concat decoder, 5 nulls each (`~/3deeg-runs/nsub`):

| participants | CLIP 2AFC | mean CD (null) | rank /144 (null) | across-cat (null) | within-cat (null) |
|---|---|---|---|---|---|
| 3 (sub01/05/09) | 0.686 | 0.0897 (0.1035) | 63.4 (74.1 ± 1.8) | 0.539 (0.489) | 0.567 (0.504) |
| 6 (odd-numbered) | 0.845 | 0.0807 (0.1013) | 55.8 (73.6 ± 2.7) | 0.596 (0.484) | 0.624 (0.511) |
| 12 | 0.842 | 0.0804 (0.1018) | 55.3 (72.9 ± 3.0) | 0.613 (0.494) | 0.571 (0.523) |

Generated-shape identity tracks CLIP decoding quality; even 3 participants beat their nulls (rank z ≈ 6). The
6-participant subset holds the strongest participants (sub01/03/05), so participant quality and count are confounded.

**A bigger readout ensemble does not help (pre-specified, locked on validation).** Ridge trio (static + full +
video window; validation 2AFC 0.839) plus three contrastive seeds, equal weight, rescaled to the training spread,
concat decoder vs 10 matched nulls (`~/3deeg-runs/ens3`):

| | CD | F@0.02 | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|---|
| 2-model ensemble (ens12) | 0.0788 | 0.086 | 55.5 | 0.126 | 0.603 | 0.600 |
| 3-seed + trio ensemble (ens3) | 0.0795 | 0.085 | 53.7 | 0.100 | 0.583 | 0.606 |
| ens3 nulls (n = 10) | 0.1023 ± 0.0033 | 0.070 | 73.4 ± 3.4 | 0.033 | 0.495 | 0.499 |

ens3 beats all 10 nulls on every metric (p = 1/11, the floor), but it is no better than the simpler ensemble: the
differences sit inside null spread. Readout engineering on the grand average has plateaued (fusion fix below).

**Generation vs retrieval: the decoder adds shape fidelity, not identity; identity is capped by category decoding.**
Retrieval baseline (`scripts/retrieval_baseline.py`): take the k training shapes whose CLIP vectors are nearest the
EEG-decoded vector (ens12) and score them like generated samples (512-point Chamfer). Compared with 20 shuffled-EEG
nulls, retrieval from the true CLIP vector, and k random training shapes of the true category:

| k = 5 | CD to own | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|
| EEG → diffusion (ens12, concat) | 0.079 | 55.5 | 0.126 | 0.603 | 0.600 |
| EEG → retrieval | 0.145 | 55.5 | 0.097 | 0.569 | 0.619 |
| null → retrieval (n = 20) | 0.177 | 72.8 ± 3.4 | 0.032 | 0.511 | 0.498 |
| true CLIP → retrieval | 0.089 | 23.6 | 0.431 | 0.507 | 0.844 |
| true category, random training shapes | 0.089 | 23.9 | 0.448 | 0.491 | 0.842 |

- EEG retrieval beats all 20 nulls on every metric (p = 1/21). Its identity equals diffusion's (rank 55.5 both). The
  decoder's gain is a much lower Chamfer: smooth, plausible shapes instead of one specific wrong training object.
- Knowing only the category reaches rank 24, top-5 45% and across-category 0.84. True-CLIP retrieval is no better,
  so CLIP's shape-identifying power is almost all category-level.
- EEG reaches 0.60–0.62 across categories against that 0.84 ceiling. The bottleneck is category information in the
  EEG, not the decoder and not within-category detail (true CLIP gives only 0.51–0.58 within categories).

**A direct category classifier does not break the ceiling.** Ridge on one-hot categories, grand average, alpha
on val, streams combined on val (static + video window + full) (`scripts/category_route.py`). 72-way, chance top-1
1.4%:

| test categories (144 objects) | top-1 | top-5 | mean rank /72 |
|---|---|---|---|
| EEG → category classifier | 0.090 | 0.271 | 22.4 |
| label-permutation nulls (n = 20) | 0.015 ± 0.013 | 0.073 | 36.1 ± 1.8 |
| EEG → CLIP regression (ens12), nearest category centroid | 0.083 | 0.292 | 17.6 |
| classifier + CLIP regression | 0.146 | 0.319 | 17.4 |

- The classifier beats all 20 nulls, but CLIP regression already ranks categories better (17.6 vs 22.4). With 7
  training objects per category, semantic targets carry more structure than one-hot labels.
- The two are complementary on top-1 (8–9% → 14.6%). Retrieval from the combined top category scores rank 55.5,
  top-5 0.121, across 0.619: the same identity as diffusion and CLIP retrieval.
- Every readout on the equal-weight grand average — ridge, contrastive, ensembles, retrieval, direct classification —
  lands at rank ≈ 55 and top-5 ≈ 10–13%. Breaking it needed a change in how participants are fused (below).

**Signal side: weight participants by reliability and fuse late — the first thing to move the plateau.**
(`scripts/weighted_grand.py`, static window.) Each participant's reliability is 5-fold CV EEG → CLIP 2AFC on
training objects only (range 0.50–0.74). Schemes were compared on val; late fusion (per-participant ridge, z-scored
predictions averaged with weights ∝ reliability − 0.5) won on val:

| CLIP 2AFC | val | test |
|---|---|---|
| equal-weight grand average (baseline) | 0.773 | 0.842 |
| early fusion, linear weights | 0.819 | 0.883 |
| early fusion, top-3 / top-6 participants | 0.786 / 0.793 | 0.831 / 0.851 |
| late fusion, equal weights | 0.882 | 0.875 |
| **late fusion, linear weights (val-selected)** | **0.889** | **0.918** |
| its shuffled-target nulls (n = 10) | | 0.511 ± 0.027 |

A single-window, single-model readout beats every earlier ensemble (ens12 0.886). Averaging EEG across people blurs
idiosyncratic topographies; averaging each person's own decoder keeps them. Retrieval from it (k = 5; 10 nulls
at rank 72.6): rank 50.3 vs 55.5 for ens12, top-5 0.139 vs 0.097, across 0.656 vs 0.619.

Extending late fusion to 3 streams × 12 participants (static window, video window, full; 36 ridges, each weighted by
its own CV reliability − 0.5; `scripts/late_fusion.py`). Chosen on val among stream subsets × weighting (val 0.917,
best of 21 configurations, so mildly optimistic): test CLIP 2AFC **0.937** (10 nulls 0.513 ± 0.027). Retrieval (k = 5)
vs 10 nulls:

| retrieval, k = 5 | CD | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|
| ens12 (previous best) | 0.145 | 55.5 | 0.097 | 0.569 | 0.619 |
| late fusion, static only | 0.137 | 50.3 | 0.139 | 0.569 | 0.656 |
| **late fusion, 3 streams** | **0.127** | **44.2** | **0.181** | **0.604** | **0.699** |
| its nulls (n = 10) | 0.176 | 72.5 ± 3.0 | 0.034 | 0.504 | 0.500 |
| true CLIP (ceiling) | 0.089 | 23.6 | 0.431 | 0.507 | 0.844 |

The readout plateau was a fusion problem: EEG averaged across people loses information that per-person decoders keep.
Across-category 0.70 closes about 40% of the gap from ens12 (0.62) to the category ceiling (0.84).
Category decoding (nearest training-category CLIP centroid, 72-way, chance 1.4%): top-1 / top-5 / mean rank
0.083 / 0.292 / 17.6 (ens12) → 0.111 / 0.361 / 15.2 (static late fusion) → **0.208 / 0.431 / 12.8** (3-stream late
fusion; first 3 nulls 0.007–0.035 / 0.06–0.10 / 34–38).

**Generation from late fusion** (concat decoder, 5 samples, 10 matched nulls each; beats all nulls on every metric,
p = 1/11, the floor):

| EEG → diffusion | CD | F@0.02 | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|---|
| ens12 (previous best) | 0.0788 | 0.086 | 55.5 | 0.126 | 0.603 | 0.600 |
| late fusion, static (pre-specified) | 0.0696 | 0.102 | 48.0 | 0.097 | 0.569 | 0.644 |
| **late fusion, 3 streams** | **0.0672** | **0.103** | **44.0** | **0.147** | **0.651** | **0.693** |
| its nulls | 0.1019 ± 0.0036 | 0.069 | 72.1 ± 1.6 | 0.032 | 0.516 | 0.507 |
| late fusion, 3 streams, FiLM decoder | 0.0691 | 0.105 | 43.9 | 0.161 | 0.628 | 0.699 |
| FiLM nulls | 0.1091 ± 0.0041 | 0.070 | 72.1 ± 2.1 | 0.027 | 0.503 | 0.501 |
| late fusion, selection-free bank (240 ridges) | 0.0726 | 0.094 | 47.5 | 0.113 | 0.622 | 0.663 |
| bank nulls | 0.1022 ± 0.0029 | 0.071 | 71.6 ± 1.3 | 0.034 | 0.505 | 0.508 |

All three late-fusion readouts beat the previous best on rank, CD, F, within- and across-category. The defensible
range for "EEG → 3D with no test-set tuning" is rank 44–48 of 144 (chance 72.5), across-category 0.64–0.70.

Mean CD 0.067 sits between the oracle's ρ = 0.45 (0.0665) and ρ = 0.3 (0.0716) rows: EEG now behaves like a CLIP
vector correlated about 0.4 with the truth (it was ≈ 0.35). Gallery: `figs/gen_latefusion_12.png` (rank 43.3, top-5
16% with the 1024-point recount; generated shape beats its same-category sibling for 67% of objects).

**Why late fusion works: not a misalignment that unsupervised alignment can fix.** Static window, test CLIP 2AFC.
Each participant's object-average features (320-d) are aligned to a shared template by generalized orthogonal
Procrustes fitted on training objects only, then averaged (early fusion), then one ridge:

| fusion | equal weights | reliability weights |
|---|---|---|
| raw early (grand average) | 0.842 | 0.883 |
| Procrustes-aligned early, full 320-d | 0.848 | 0.888 |
| Procrustes-aligned early, PCA 100 / 200 | 0.800 / 0.822 | 0.840 / 0.868 |
| **late (per-participant ridge, predictions averaged)** | **0.875** | **0.918** |

The fitted rotations are far from identity (mean |diag| 0.16), yet they barely help. Participants do not share one
code up to a rotation. Each person's EEG needs its own supervised mapping to CLIP, which only late fusion provides.

**Train each person's decoder on single trials, not object averages.** Static window, per-participant ridge,
1008 training trials (2 per object) vs 504 object averages; weights unchanged:

| late fusion, static | equal (val / test) | reliability (val / test) |
|---|---|---|
| object-average training | 0.882 / 0.875 | 0.889 / 0.918 |
| **single-trial training** | 0.895 / 0.901 | **0.905 / 0.939** |
| both, summed | 0.894 / 0.890 | 0.900 / 0.929 |

Single-trial training wins on val as well as test. Two noisy views per object regularise each ridge better than their
mean. Extended with `late_fusion.py --trials` (10 nulls each, test 2AFC 0.512–0.519):

| CLIP readout | val | test | within-cat | cat top-1 / top-5 | retrieval rank (k = 5) / top-5 |
|---|---|---|---|---|---|
| ens12 | — | 0.886 | 0.722 | 0.083 / 0.292 | 55.5 / 0.097 |
| 3 streams, averages | 0.917 | 0.939 | 0.806 | 0.208 / 0.431 | 44.2 / 0.181 |
| 3 streams, trials | 0.928 | **0.959** | 0.833 | **0.222** / 0.465 | 44.8 / 0.188 |
| bank, averages | 0.925 | 0.932 | 0.847 | 0.174 / 0.465 | 47.9 / 0.167 |
| bank, trials | **0.943** | 0.948 | 0.806 | 0.201 / **0.500** | 48.4 / 0.153 |

Single trials push CLIP and category decoding higher (category top-5 now 50%, 36× chance). Nearest-neighbour retrieval
does not move, but generation does (concat decoder, 10 nulls each, all beaten on every metric):

| EEG → diffusion | CD | F@0.02 | rank /144 | top-5 | within | across |
|---|---|---|---|---|---|---|
| ens12 (start of today) | 0.0788 | 0.086 | 55.5 | 0.126 | 0.603 | 0.600 |
| 3 streams, averages | 0.0672 | 0.103 | 44.0 | 0.147 | 0.651 | 0.693 |
| **3 streams, single trials** | **0.0651** | **0.108** | **40.2** | **0.165** | 0.644 | **0.733** |
| bank, single trials (no selection) | 0.0674 | 0.102 | 43.9 | 0.138 | **0.649** | 0.694 |
| 3 streams, single trials, FiLM decoder | 0.0640 | 0.115 | 39.2 | 0.182 | 0.647 | 0.742 |
| nulls (all three) | 0.103–0.110 | 0.068–0.071 | 72–73 | 0.030–0.035 | 0.50 | 0.49–0.51 |

Retrieval snaps to one of 504 training shapes, so finer CLIP gains do not change its pick. The decoder interpolates
and uses them. CD 0.0651 is on the oracle curve between ρ = 0.45 (0.0665) and ρ = 0.6 (0.0614): the EEG now acts like
a CLIP vector correlated about 0.5 with the truth, up from about 0.35 at the start of the day.

**Per-person decoders should stay linear.** Static window, single-trial training, late fusion with the same weights.
RBF kernel ridge per person (γ·d ∈ {0.1, 0.3, 1, 3}, α ∈ {0.1 … 100}, picked on val) loses to linear ridge: val 0.877 /
test 0.904 vs 0.905 / 0.939; summing both 0.906 / 0.930. Val chose the widest kernel (most linear) for 10 of 12
people. At about 1000 trials per person there is no exploitable nonlinear structure.

**Contrastive adds nothing on top.** Mixing the 3-seed contrastive encoder into the best late fusion at weight 0.25
or 0.5 leaves test 2AFC at 0.956–0.958 and category top-1 at 0.20–0.22. The ridge late fusion already holds what the
contrastive model found.

**Sample selection adds nothing.** For the best generation, scoring each object's medoid of 5 samples instead of
sample 0: rank 39.7 vs 39.8, top-5 0.188 vs 0.181, within 0.653 both, CD 0.0790 vs 0.0785. Nulls are unchanged too. The
decoder's samples for a given CLIP vector are consistent; the conditioning, not sampling noise, sets the result.

**Guidance away from the mean shape trades fidelity for little identity.** Sampling with
eps = eps(c) + w·(eps(c) − eps(mean training CLIP)) (`n3d.diffusion sample --guidance w`; no retraining), best readout,
concat decoder, real only:

| w | CD | F@0.02 | rank | top-5 | within | across |
|---|---|---|---|---|---|---|
| 0 | 0.0651 | 0.108 | 40.2 | 0.165 | 0.644 | 0.733 |
| 0.5 | 0.1061 | 0.093 | 38.2 | 0.178 | 0.647 | 0.738 |
| 1 | 0.1858 | 0.069 | 38.5 | 0.185 | 0.644 | 0.747 |
| 2 | 0.4984 | 0.035 | 40.8 | 0.182 | 0.614 | 0.717 |

Identity moves by ~2 ranks (inside the ±7 bootstrap CI) while shapes distort badly. Not adopted. The decoder was never
trained on the reference condition, so a decoder trained with condition dropout remains the clean version of this test.

**Classifier-free guidance with a trained null.** The same concat decoder retrained with condition dropout
(`modal_n3d.py::cfgtrain --drop 0.1`, 30k steps; run `cfg_clip_pn_concat_s0`). True-CLIP quality unguided: CD 0.0447,
rank 23.4, top-5 0.50. Guidance toward the zero-condition null (`--guidance w --guidance-null zeros`), best readout:

| w | CD | F@0.02 | rank | top-5 | within | across |
|---|---|---|---|---|---|---|
| 0 | 0.0654 | 0.104 | 40.2 | 0.153 | 0.647 | 0.719 |
| 0.5 | 0.0702 | 0.107 | 38.7 | 0.186 | 0.644 | 0.733 |
| 1 | 0.0746 | 0.100 | 39.1 | **0.201** | 0.639 | 0.738 |
| 2 | 0.0795 | 0.088 | 40.4 | 0.193 | 0.646 | 0.733 |

A trained null keeps shapes intact (CD 0.075 at w=1 vs 0.186 with the mean reference). Top-5 rises from .15 to .20
and mean rank barely moves (40.2 to 39.1). Against 10 shuffled-target readouts through the same guided decoder, w=1
beats every null on every metric (p = .091 floor): CD 0.0746 vs 0.121, rank 39.1 vs 72.7±1.5, top-5 0.201 vs
0.029±0.015 (7x), within 0.639 vs 0.492, across 0.738 vs 0.499. Guidance sharpens the real readout, not the nulls.
Highest top-5 so far, at a CD cost of 0.065 to 0.075.

FiLM replication (`cfg_clip_pn_film_s0`, same recipe; true CLIP CD 0.0423, rank 21.5, top-5 0.54). Unguided: CD
0.0642, rank 38.7, top-5 0.164. w=1: CD 0.0706, F 0.109, rank 38.4 vs null 72.5±1.7, top-5 0.199 vs 0.028±0.012,
within 0.629 vs 0.502, across 0.722 vs 0.503. Beats all 10 nulls on every metric. Guidance gives the same top-5 gain
(+.035 to +.05) on both decoders; the architecture does not matter.

**Calibration budget: labelled objects per person.** 3-stream single-trial late fusion, each person's decoders
(and reliability weights) fit on a random subset of the 504 training objects (3 draws per size):

| labelled objects per person | 72 | 144 | 216 | 288 | 360 | 432 | 504 |
|---|---|---|---|---|---|---|---|
| per category | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| CLIP 2AFC | 0.622 | 0.790 | 0.859 | 0.904 | 0.922 | 0.941 | 0.957 |
| category top-1 | 0.023 | 0.046 | 0.081 | 0.116 | 0.164 | 0.181 | 0.222 |

2AFC passes 0.90 with about 4 labelled objects per category (≈ 290 objects, 2 trials each). Category top-1 is still
rising steeply at 7 per category, so more labelled data per person is a second open lever, alongside more people.

**When per-person decoding helps: the evoked peak, not the sustained response.** Per window, test CLIP 2AFC for one
ridge on the grand average vs late fusion across the 12 participants (`figs/latefusion_time_12.png`):

| static-image window | 100–300 ms | 200–400 | 300–500 | 400–600 | 500–700 | 600–800 | 700–900 | 800–1000 |
|---|---|---|---|---|---|---|---|---|
| grand average | 0.509 | 0.672 | 0.842 | 0.834 | 0.787 | 0.771 | 0.767 | 0.759 |
| late fusion, reliability weights | 0.619 | 0.789 | 0.918 | 0.902 | 0.850 | 0.803 | 0.778 | 0.761 |
| within-category, grand → late | 0.57 → 0.53 | 0.56 → 0.65 | 0.67 → 0.79 | 0.68 → 0.71 | 0.65 → 0.74 | 0.63 → 0.74 | 0.65 → 0.71 | 0.69 → 0.60 |

Video stream: the onset window rises from 0.672 to 0.827; windows from sample 100 onward gain nothing (within ±0.07).
The person-specific information sits in the stimulus-evoked response (≈ 100–600 ms). There, topographies differ across
people and averaging them blurs the code. The sustained, late response gains nothing, consistent with a weaker or more
shared signal. LOSO pointed the same way: the coarse code transfers across people, the fine code does not.

**The late-fusion gain is not configuration search.** A selection-free bank: every participant × 20 streams (static
windows of 50 samples starting every 25; video-stream windows of 100 samples starting every 50; full), 240 ridges, each weighted
only by its train-object CV reliability − 0.5. Val chooses nothing except each ridge's alpha:

| CLIP readout | val | test | within-category | category top-1 |
|---|---|---|---|---|
| ens12 (previous best) | — | 0.886 | 0.722 | 0.083 |
| late fusion, 3 streams (val-selected) | 0.917 | 0.937 | 0.806 | 0.208 |
| **bank, reliability weights (no selection)** | 0.925 | **0.931** | **0.847** | 0.174 |
| bank, squared weights | 0.911 | 0.935 | | 0.167 |
| bank, equal weights | 0.891 | 0.846 | | 0.118 |

- Selection optimism is about 0.006 of 2AFC. The weighting carries the gain: equal-weight fusion of the same 240
  ridges falls back to 0.846.
- Within-category CLIP 2AFC (same category, different object) rises from 0.72 to 0.81–0.85: per-person decoders
  recover instance-level detail that the grand average washed out.
- Reliability by window peaks for static windows starting 300–400 ms (mean weight 0.09–0.10), then full features
  (0.06). Video-stream windows beyond the first two (samples 0–150) contribute little (≤ 0.02).

**More participants keep helping, with no saturation at 12.** Late fusion (3 streams) on random participant subsets,
30 draws per size (weights and decoders fixed per participant, so a subset is just a sum):

| participants | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|
| CLIP 2AFC | 0.669 | 0.724 | 0.780 | 0.804 | 0.876 | 0.902 | 0.922 | 0.937 |
| category top-1 (72-way) | 0.036 | 0.051 | 0.073 | 0.088 | 0.117 | 0.146 | 0.165 | 0.188 |

Category top-1 grows almost linearly, about +1.4 points per participant (r = 0.99). Random subsets remove the
strong-participant confound of the earlier 3/6/12 table. More people, not a better model, is the next lever.

**Chance is not uniform: the Chamfer rank has a typicality prior, and EEG helps most where the prior fails.** Per
object, the rank of its own shape among 144 (ensemble, concat decoder, 5 samples, 512 points) vs the mean of 5 null
generations (`~/3deeg-runs/ens12/perobj_ranks.npz`). "Distinctiveness" = an object's mean Chamfer to the other 143
true shapes.

- Null ranks are almost fully set by distinctiveness (Spearman ρ = 0.89): a near-mean generated shape is close to
  typical objects whatever the EEG says. Real ranks follow it far less (ρ = 0.42).
- EEG gain (null rank − real rank) grows with distinctiveness (ρ = 0.18, p = .03):

| shape tertile | real rank | null rank | gain | top-5 real | top-5 null |
|---|---|---|---|---|---|
| typical | 33.4 | 41.5 | +8.1 | 0.17 | 0.10 |
| middle | 56.2 | 73.0 | +16.8 | 0.06 | 0.03 |
| atypical | 75.0 | 103.1 | +28.1 | 0.10 | 0.00 |

- Dose-response with CLIP decoding: gain +23.9 / +16.9 / +12.3 ranks for objects whose CLIP vector was decoded
  well / middling / poorly (ρ = −0.16, p = .056).
- Category effects replicate across the two test objects of a category (ρ = 0.25, p = .03). Best: television, snowman,
  Christmas tree, mug, keg. Worst: pottery, soccer ball, helicopter, ring, bench, spider, table, mallet.

Repeated on the best readout (3-stream single-trial late fusion, `~/3deeg-runs/lf3t/perobj_ranks.npz`): null ranks
still follow distinctiveness (ρ = 0.85), real ranks much less (ρ = 0.26), and gain grows with distinctiveness
(ρ = 0.30, p = .0003):

| shape tertile | real rank | null rank | gain (ens12 gain) | top-5 real / null |
|---|---|---|---|---|
| typical | 25.1 | 43.8 | +18.7 (+8.1) | 0.21 / 0.07 |
| middle | 40.3 | 74.9 | +34.6 (+16.8) | 0.15 / 0.02 |
| atypical | 53.5 | 99.0 | +45.6 (+28.1) | 0.17 / 0.00 |

The better readout doubles the gain in every tertile. Atypical objects, which a prior never gets right, now land in the
top 5 for 17% of objects.

So uniform chance (72.5) understates the typical-object baseline and overstates the atypical one. Per-object null
baselines are the right comparison, and the EEG signal is real on the shapes a prior cannot guess.

**Zero-shot categories: the readout decodes categories it never saw.** `scripts/zeroshot_category.py` refits the
3-stream late fusion (object averages) with whole categories held out: 12 folds of 6 categories. Every ridge, alpha
(val objects of seen categories) and reliability weight uses only the 66 seen categories. Each of the 144 test
predictions comes from a readout with no EEG from its category. Category identification is against CLIP prototypes
(mean CLIP of each category's training objects; stimulus features, no EEG). Nulls: 5 shuffled-target refits.

| | CLIP 2AFC | within category | category top-1 | top-5 | mean rank /72 |
|---|---|---|---|---|---|
| in-distribution (lf3, same scoring) | 0.939 | 0.806 | 0.208 | 0.431 | 12.8 |
| **zero-shot (held-out categories)** | **0.833** | **0.806** | 0.035 | 0.174 | 22.4 |
| nulls (5) | 0.44–0.56 | 0.47–0.64 | 0–0.014 | 0.02–0.06 | 33–38 |

The EEG→CLIP map transfers to new categories: 2AFC drops only from .94 to .83, and every null sits near .5.
Within-category discrimination is unchanged (.806 both; 72 pairs, one per category). The within-category signal is
generic shape/appearance coding, not a memorised category template. Placing a new category among 72 is harder (top-5
.17 vs .43 seen; null ~.04). Category identity needs examples, but the space the EEG maps into is shared.

Zero-shot predictions through the concat decoder (which did see these categories' shapes) beat all 5 nulls on every
metric (p = .167 floor): rank 52.9 vs 72.8±2.6, top-5 0.086 vs 0.028, within 0.608 vs 0.511, across 0.629 vs 0.495,
CD 0.0740 vs 0.106. The fully zero-shot version also retrains the decoder without the held-out categories
(`modal_n3d.py::zsdec`: two decoders, each missing 36 categories; `n3d.zs_merge`).

**Fully zero-shot EEG → 3D.** Two concat decoders, each trained (30k steps, 252 objects) without one half of the
categories (folds 0–5 / 6–11 above). Every test object is generated by the decoder that never saw its category, from
the readout that never saw its category: no stage of the pipeline has seen the category. Control: the same two
decoders on the half they did see (same training size).

| | CD | within | across | rank /144 | top-5 |
|---|---|---|---|---|---|
| true CLIP, unseen-category decoder | 0.0657 | 0.544 | 0.699 | 43.3 | 0.144 |
| true CLIP, seen-category decoder | 0.0395 | 0.624 | 0.865 | 21.8 | 0.483 |
| **EEG, fully zero-shot** | **0.0778** | **0.625** | **0.635** | **52.5** | **0.107** |
| EEG, zero-shot readout + seen decoder | 0.0754 | 0.590 | 0.643 | 54.1 | 0.097 |
| nulls (15, fully zero-shot) | 0.106±0.005 | 0.503±0.030 | 0.493±0.024 | 73.3±2.5 | 0.030±0.012 |

Fully zero-shot generation beats all 15 nulls on every metric (p = .0625 floor). Distance from the null mean: rank
z −8.2, top-5 +6.6, CD −6.2, across +6.0, within +4.1. The seen-decoder control also beats all 15 (rank z −6.1). From true CLIP,
the decoder generalises imperfectly to unseen categories (rank 22 → 43). From EEG it makes no difference (52.5 vs
54.1): the EEG readout, not the decoder's knowledge of the category, limits generation.

**FiLM replication of fully zero-shot** (`zsdec --models pn_film`, `zsmerge --model pn_film --out zsmergefilm`; same
halves, readout and nulls 0–4). Fully zero-shot: CD 0.0805, within 0.611, across 0.633, **rank 51.1**, top-5 0.074 vs
5 nulls CD 0.110±0.003, rank 72.1±1.3, top-5 0.029±0.015. It beats all 5 on every metric (p = .167 floor; rank z −16.7,
CD −9.1, across +6.3, within +5.4, top-5 +3.0). The seen-decoder control: rank 50.6, top-5 0.094. From true CLIP, unseen
40.9 vs seen 22.3. Both decoder types land at rank 51–53, so the zero-shot claim does not rest on one architecture. FiLM
has lower top-5 than concat (.074 vs .107).

**Which categories transfer** (`scripts/zeroshot_transfer.py`, per-category zero-shot CLIP 2AFC). Transfer tracks how
well a category decodes when seen (Spearman ρ .71, p 5e-12). It weakly tracks the CLIP similarity to the nearest seen
category (ρ .26, p .03; far / middle / near tertiles .796 / .851 / .859). **Animals transfer best:** the 9 animal
categories reach zero-shot .911 vs .825 for the rest (category-label permutation p .0008). Holding them out costs half
as much (.052 vs .111, p .001). Best: elephant .99, frog .98, cat .98, shark .96. Worst: remote control .56, bed .59,
telephone .60, fire extinguisher .62. Caveat: animals also have close seen relatives (cat ↔ kitten). The animacy
reading fits the animate/inanimate axis of ventral visual cortex. Animals do sit closer to a seen category (nearest-seen
cosine .55 vs .45). Regressing per-category zero-shot score on animacy plus nearest-seen similarity, animacy keeps a
+.078 effect (permutation p .012). Adding in-distribution score as a third covariate leaves +.045 (p .04). Animacy is
not explained by nearest-category CLIP proximity alone.

**But the animal advantage needs other animals.** `scripts/zeroshot_animals.py` holds out all 9 animal categories at
once, so no animal is seen. Score per held-out object is one-sided CLIP 2AFC against all 143 other test objects.

| held out | animals | 19 random inanimate 9-category sets |
|---|---|---|
| all 9 together (no relatives seen) | 0.728 | 0.752 ± 0.045 (p animals > controls .70) |
| 12-fold run (other members seen) | 0.840 | 0.713 ± 0.055 |
| cost of removing the relatives | **0.112** | −0.038 ± 0.047 (z ≈ 3.2) |

With no animal seen, a new animal decodes like any other category. The earlier advantage is transfer within the
animate domain: the readout learns an "animal" direction from the animals it sees and reuses it for a new animal, a
domain-level structure broader than the single nearest category. The EEG does not carry animacy as a dimension the
readout gets for free.

**A new participant needs no calibration to beat 144 labelled objects of their own** (`scripts/newsubject.py`).
Leave-one-participant-out, 3 streams, the newcomer's own test CLIP 2AFC (single person; 3 calibration draws per k,
alphas from the k calibration objects only):

| labelled objects from the newcomer | 0 | 24 | 72 | 144 | 288 | 504 |
|---|---|---|---|---|---|---|
| own ridge | – | 0.532 | 0.555 | 0.577 | 0.625 | 0.668 |
| others' EEG mapped into the newcomer's space | – | 0.530 | 0.553 | 0.574 | 0.614 | – |
| **other 11 people's decoders, applied unchanged** | **0.605** | | | | | |

The other people's decoders, applied unchanged to a new brain, reach .605. That equals about 200 of the newcomer's own
labelled objects. Feature-space alignment (ridge from each source's features to the newcomer's, fit on the k shared
objects) only adds noise: with few objects the map is worse than the identity. Per-person z-scoring of
channel × time features already puts people in a common enough space. Combining the group decoders with the newcomer's
own (`scripts/newsubject_group.py`; z-average, weight on own chosen by 5-fold CV on the k calibration objects):

| k | 24 | 72 | 144 | 288 | 504 |
|---|---|---|---|---|---|
| group + own | 0.602 | 0.605 | 0.613 | 0.644 | 0.676 |
| mean CV weight on own | .06 | .03 | .15 | .31 | .40 |

The newcomer's own labels barely move the result until ~150 objects. Even at 504 the group still adds +.009 over own
alone and keeps 60% of the weight. Adapting the group decoder instead (ridge on the residual of the mean group decoder, alpha
by CV on the k objects): .563 / .593 / .610 / .643 / .682. That is worse than averaging for small k, where CV on a
few objects picks the alpha badly, and best at 504 (.682). For calibration under ~300 objects, average; do not adapt.

**Rigid alignment does not help here either** (`scripts/newsubject_rigid.py`). The newcomer's features are mapped onto
each other person's by orthogonal Procrustes plus one scale (shift/rotate/stretch, fit on the k calibration objects),
then that person's full decoder is applied: .529 / .554 / .572 / .615 / .648 at k = 24 / 72 / 144 / 288 / 504. That is
below the unaligned group (.605) at every k, and below the newcomer's own decoder at 504 (.668). Per-person z-scoring
of channel × time features already aligns people; any learned rotation fit on ≤504 objects adds noise. This differs
from THINGS-EEG2 (teammate: rigid +3.9 points at 500 images), where the inputs are whitened 17-channel signals into a
deep encoder rather than z-scored ridge features. The shared conclusion is that zero-label cross-person decoding is a
strong prior. The best alignment method depends on the representation.

**3D generation vs number of participants** (`scripts/scaling_gen.py`: saved per-person bank predictions, object
averages, fused over random subsets; FiLM decoder; real only, nulls sit at rank ~72.5):

| people | 1 | 1 | 2 | 2 | 3 | 3 | 6 | 6 | 9 | 9 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP 2AFC | .723 | .657 | .735 | .800 | .866 | .872 | .878 | .785 | .881 | .846 | .931 |
| rank /144 | 62.9 | 69.8 | 61.1 | 62.5 | 52.1 | 52.4 | 50.7 | 60.4 | 54.4 | 58.1 | 46.7 |
| top-5 | .031 | .033 | .033 | .028 | .097 | .089 | .089 | .069 | .057 | .029 | .083 |

Generation rank follows the fused readout's CLIP 2AFC almost linearly (Pearson r = −.95, p 1e-5; Spearman −.91). It
follows head count less tightly (Spearman −.77): which people are fused matters as much as how many. The two 6-person
draws differ by 10 ranks. Every gain in the brain readout converts into better 3D identification. The single-trial
readout (rank 39.2 at 2AFC .959) beats this object-average line's prediction (46.4). 2AFC saturates near 1 while
generation keeps improving, so 2AFC understates late readout gains.

**Zero-calibration EEG → 3D for a new person** (`scripts/newsubject_gen.py`). Every test object is decoded from ONE
held-out person's EEG (object i → person i mod 12) by the other 11 people's decoders, with no labels from that person.
FiLM decoder. Nulls: all source decoders refit on shuffled targets (10).

| | CLIP 2AFC | CD | within | across | rank /144 | top-5 |
|---|---|---|---|---|---|---|
| new person, no calibration | 0.605 | 0.111 | 0.526 | 0.536 | **65.8** | **0.068** |
| nulls (10) | 0.44–0.51 | 0.111±0.006 | 0.495±0.017 | 0.503±0.016 | 72.6±1.7 | 0.036±0.014 |

It beats all 10 nulls on identity (rank z −4.0, top-5 ×1.9, within z +1.8, across z +2.1; p = .091 floor) but not on
CD (z 0). A single new brain with no calibration carries enough to tilt generation toward its object. It is far from
the 12-person fused result (rank 39): one person's EEG is the limit, not the method.

**Guidance does not rescue the weak-signal regime.** The CFG FiLM decoder (`cfg_clip_pn_film_s0`) on the same readout
(`runs/nscfg_chain.sh`): w = 0 rank 64.7, top-5 0.082, CD 0.107. w = 1 rank 65.2, top-5 0.085, CD 0.121 vs 10 nulls at
w = 1: rank 73.0±2.0, top-5 0.037±0.012 (beats all 10 on rank, top-5 and across; not on CD or within). In
distribution, w = 1 had raised top-5 from 0.153 to 0.201. Here it changes nothing: guidance amplifies whatever the
condition says, and a single new brain's condition says little.

**Zero-shot transfer over time** (`scripts/zeroshot_category.py --streams <window>`, one window per run, same 12
category folds; in-distribution = per-window late fusion from the time-course analysis). Retained = (zero-shot − .5) /
(in-distribution − .5):

| window | stat50 | stat75 | stat100 | stat125 | stat150 | stat200 | dyn0 | dyn100 | dyn300 | dyn500 |
|---|---|---|---|---|---|---|---|---|---|---|
| in-distribution | .789 | .918 | .902 | .850 | .803 | .761 | .827 | .663 | .554 | .612 |
| zero-shot | .676 | .807 | .807 | .724 | .689 | .677 | .749 | .631 | .501 | .560 |
| retained | .61 | .73 | .76 | .64 | .62 | .68 | .76 | .80 | – | .53 |

Every informative window keeps 60–80% of its above-chance signal on unseen categories. Retention peaks with the signal
itself (stat75–100, video onset), with no clear early-general / late-specific split. Whatever the EEG encodes at each
moment is mostly category-general. Single runs, no per-window nulls; read as a profile, not per-window tests.

## Ocular-artifact control (`scripts/ocular_control.py`)

Why: the released EEG has no channel names. The paper reports no ICA/EOG correction. The rotating-object videos were
free-viewed (fixation cross only between blocks). Object-specific gaze could reach the decoder through ocular artifacts.

> **Montage correction (2026-11-24).** The tables below used an actiCAP-64 guess for the channel order. The first author
> gives the Neuroscan Quik-Cap 64 order (`chan_order_ori`, gzq17/neuro-3D GitHub issue #2; preprocessing at commit
> a21e6bf reads Neuroscan `.cnt` and re-references to FZ). The data fit it: FZ/FCZ/CZ have the lowest variance (near
> the reference), O1–OZ and FP1–FPZ correlate 0.8–0.9, FP1–O2 anticorrelates, and under these names the VEP peaks
> are all parieto-occipital (PO4–PO8, P6, O1/O2) and blink amplitude peaks at FP1/FPZ/FP2 and the mastoids. The
> authors have not confirmed it for the released arrays (issue #9). Under the true names the named subsets below were
> mislabelled: "occipital" was C2/C4/C6/CB1/O1/OZ/O2/CB2, "frontal" was FP1/FPZ/FP2/F5/M1/TP7/CP5/CP3, "posterior" was
> 14/30 posterior, and three of the four "EOG" derivations were not ocular (FT9−FT10 was really CP6−P3), so the
> "EOG-regressed posterior" row regressed out posterior signal. **Only the two data-driven rows (top-8 blink / top-8
> VEP) stand.** Rerun with the Neuroscan order (`--montage neuroscan`, now the default): see "Neuroscan rerun" below.

**Channel-order test** (`scripts/montage_test.py`, training trials, each person separately). Nearby electrodes
correlate by volume conduction, so the right order makes signal correlation fall with scalp distance. Score: Spearman ρ
between pairwise distance (MNE standard_1005 positions; CB1/CB2 → I1/I2) and pairwise correlation of the video-epoch
signals (per-trial offsets removed), over the 1,953 pairs of the 63 non-flat channels. Null: 1,000 random relabellings.

| order | median ρ (range) | median z vs relabellings | beats all 1,000 | evoked-response ρ |
|---|---|---|---|---|
| Neuroscan (author's `chan_order_ori`) | −0.56 (−0.50 to −0.65) | −15.4 | 12/12 | −0.48 |
| actiCAP-64 (earlier guess) | −0.07 (−0.04 to −0.13) | −2.3 | 1/12 | −0.06 |

- Dropping pairs at r > 0.99 (0–27 per person, likely interpolated channels) changes nothing: −0.56 vs −0.07.
- **Reference found.** Channel index 9 is exactly constant within every trial in all 12 people. That is FZ in the
  Neuroscan order (the reference in the authors' preprocessing), FC2 in actiCAP. The quietest remaining channels are
  FZ's neighbours (F1, F2, FCZ, FC1, FC2), and variance rises with distance from FZ (median ρ = 0.73).
- actiCAP scores slightly below chance (z −2.3) only because both orders run roughly front to back.
- One sentence: *The Neuroscan order fits scalp geometry (median ρ = −0.56, beating all 1,000 label permutations in
  12/12 people); the actiCAP order does not (ρ = −0.07), and channel 9 (FZ) is flat in every trial, i.e. the reference.*

**Neuroscan rerun (2026-11-24, current).** Same pipeline (per-person ridge, object averages, 3 streams, test 2AFC, 5
nulls per subset), true channel names. Subsets: occipital O1 OZ O2 PO7 PO3 POZ PO4 PO8; frontal FP1 FPZ FP2 AF3 AF4 F7
F8 F5 F6; posterior = all CP*/P*/PO*/O*/TP*/CB* (30); EOG derivations VEOG (FP1+FPZ+FP2)/3, HEOG F7−F8 and FT7−FT8,
FP1−FP2 (no true EOG electrodes; mastoids M1/M2 are in the cap), regressed per person on training trials.

| channels | n | static | video window | full | fused | null fused |
|---|---|---|---|---|---|---|
| all | 64 | 0.918 | 0.803 | 0.863 | 0.937 | — |
| occipital | 8 | 0.946 | 0.760 | 0.924 | 0.968 | 0.53 ± 0.04 |
| posterior | 30 | 0.959 | 0.828 | 0.897 | **0.972** | 0.53 ± 0.03 |
| **posterior, EOG regressed out** | 30 | 0.955 | 0.825 | 0.902 | **0.971** | 0.54 ± 0.04 |
| frontal | 9 | 0.621 | 0.640 | 0.731 | 0.752 | 0.51 ± 0.04 |
| 4 virtual EOG derivations | 4 | 0.597 | 0.613 | 0.709 | 0.725 | 0.51 ± 0.04 |
| data-driven: top-8 blink (FP2 FP1 M1 M2 FPZ CB1 CB2 O2) | 8 | 0.881 | 0.649 | 0.806 | 0.905 | 0.50 ± 0.05 |
| data-driven: top-8 VEP (PO5 PO4 PO7 PO3 PO6 PO8 O1 O2) | 8 | 0.940 | 0.767 | 0.887 | 0.960 | 0.53 ± 0.03 |

EEG → 3D from the cleaned readout (bench FiLM, 5 samples, 100 steps, 10 nulls refit on shuffled targets):

| readout | CD ↓ | within | across | rank /144 ↓ | top-5 |
|---|---|---|---|---|---|
| all 64 channels | 0.0691 | 0.628 | 0.699 | 43.9 | 0.161 |
| posterior, EOG regressed out (Neuroscan) | 0.0715 | 0.649 | 0.696 | 44.1 | 0.165 |
| its 10 nulls | 0.111 ± 0.006 | 0.51 ± 0.03 | 0.50 ± 0.03 | 72.5 ± 3.1 | 0.04 ± 0.01 |

- **The readout is visual cortex.** 8 true occipital channels beat all 64 (0.968 vs 0.937); 30 posterior channels give
  0.972. Frontal channels and EOG derivations decode far less (0.75 / 0.73).
- **EOG regression removes nothing** (posterior 0.972 → 0.971; video window 0.828 → 0.825). The earlier
  "video-window caveat" (0.817 → 0.741) was an artifact of the wrong montage: it regressed out posterior signal.
- **3D generation from posterior, EOG-cleaned EEG matches all channels** (rank 44.1 vs 43.9, top-5 0.165 vs 0.161) and
  beats all 10 nulls on every metric (p = 0.091, floor for 10; rank z −9.1). The earlier cost (rank 48.0) is withdrawn.
- Remaining limit: no true EOG channels, so eye signals that project onto posterior sites cannot be fully excluded;
  but they would have to be absent from FP1/FPZ/FP2 and the F7−F8 HEOG while present posteriorly.
- One sentence: *Decoding comes from occipito-parietal channels and survives regressing out frontal EOG proxies with no
  loss, in both the CLIP readout (0.971) and 3D generation (rank 44.1 vs 43.9).*

Montage (superseded, see box). Channels assumed in BrainVision actiCAP-64 default order, checked against the data on training trials:

- Blink-like peak-to-peak amplitude ranks F7, Fp1, AF7, FC3, Fp2 highest (frontal), then PO7/PO8/PO4.
- The visual evoked response at the GFP peak ranks CP4, P1, CPz, TP8, P2, P6, PO3, PO4 highest (posterior).
- Consistent with the assumed order, not proof of it. The two data-driven groups below need no montage.

Late-fusion CLIP readout (per-person ridge, object averages, 3 streams), test 2AFC, 5 nulls per subset (fused null
0.49–0.54):

| channels | n | static | video window | full | fused |
|---|---|---|---|---|---|
| all | 64 | 0.918 | 0.803 | 0.863 | 0.937 |
| occipital (O1/Oz/O2/PO3/POz/PO4/PO7/PO8) | 8 | 0.918 | 0.720 | 0.877 | 0.942 |
| posterior (CP*, P*, PO*, O*, TP*) | 30 | 0.930 | 0.817 | 0.901 | 0.959 |
| **posterior, EOG regressed out** | 30 | **0.919** | **0.741** | **0.872** | **0.942** |
| frontal (Fp1/Fp2/AF3/AF4/AF7/AF8/F7/F8) | 8 | 0.737 | 0.612 | 0.743 | 0.791 |
| 4 virtual EOG derivations | 4 | 0.784 | 0.655 | 0.841 | 0.863 |
| data-driven: top-8 blink channels | 8 | 0.881 | 0.649 | 0.806 | 0.905 |
| data-driven: top-8 visual-response channels | 8 | 0.940 | 0.767 | 0.887 | 0.960 |

EOG regression: VEOG (Fp1+Fp2)/2, HEOG F7−F8, AF7−AF8, FT9−FT10. Fit by least squares per person on training trials
over all time points, then subtracted from the posterior channels.

- **Decoding lives where vision lives.** Eight occipital channels match all 64 (0.942 vs 0.937). Posterior channels
  with the EOG signals regressed out keep 0.942. The headline readout does not depend on ocular activity.
- **Caveat: the video window.** Regression lowers the posterior video-window score 0.817 → 0.741, so part of the
  video-window signal is shared with the EOG derivations. Static images (0.5 s) are barely touched (0.930 → 0.919).
- **Frontal and virtual-EOG channels decode too** (0.79 / 0.86). Without true EOG electrodes this is ambiguous: frontal
  sites pick up posterior brain sources by volume conduction, as well as eye movements. So we claim the posterior,
  EOG-regressed readout is sufficient. We do not claim the frontal signal is ocular.
- Post hoc (not adopted): dropping the 34 anterior channels raises fused 2AFC to 0.959. Chosen after seeing test, so
  it is not a headline number. It would need val selection.

EEG → 3D from the EOG-cleaned readout. Fused test readouts of both subsets exported (rescaled to the training CLIP
spread), sampled by the bench FiLM decoder (5 samples, 100 steps), scored against 10 nulls each. Each null is the same
pipeline refit on shuffled training targets.

| readout | CD ↓ | within-cat 2AFC | across-cat 2AFC | mean rank /144 ↓ | top-5 |
|---|---|---|---|---|---|
| all 64 channels | 0.0691 | 0.628 | 0.699 | 43.9 | 0.161 |
| posterior, EOG regressed out | 0.0762 | 0.592 | 0.661 | 48.0 | 0.138 |
| nulls (mean ± sd, both) | 0.110 ± 0.004 | 0.50 ± 0.03 | 0.50 ± 0.02 | 72.3 ± 2.1 | 0.03 ± 0.01 |

- Both beat all 10 of their nulls on every metric (p = 0.091, the floor for 10 nulls). Rank z = −11.5 cleaned,
  −13.4 all channels.
- Removing EOG and the anterior channels costs some generation quality (rank 43.9 → 48.0, top-5 0.161 → 0.138), in line
  with the video-window drop above. Most of the effect survives. 3D generation, like the CLIP readout, does not rest
  on ocular activity.

## Primitive (cuboid) decoder (`scripts/prim_decoder.py`)

Does the output representation matter? CLIP → K oriented boxes (12 numbers each: centre, log half-extents, 6D
rotation), MLP trained on rendered Chamfer only; boxes fit to each object by k-means + PCA (oracle). True test CLIP,
144 test objects, same identification harness as the diffusion decoders (2048-point Chamfer, rank among 144). 3 seeds
× 4000 steps per K (mean; rank sd 0.1–1.6). Shuffled = same model, test CLIP permuted.

| output | CD ↓ | rank /144 ↓ | top-5 | within | across |
|---|---|---|---|---|---|
| diffusion FiLM (8192 points) | 0.0461 | 20.9 | 0.556 | 0.676 | 0.874 |
| diffusion concat | 0.0435 | 21.3 | 0.519 | 0.654 | 0.854 |
| 1 box (12 numbers) | 0.0590 | 22.4 | 0.370 | 0.657 | 0.845 |
| 2 boxes | 0.0476 | 19.5 | 0.433 | 0.627 | 0.863 |
| 3 boxes | 0.0453 | 19.7 | 0.465 | 0.637 | 0.854 |
| 4 boxes | 0.0441 | 20.2 | 0.463 | 0.627 | 0.866 |
| 8 boxes (96 numbers) | 0.0434 | 20.3 | 0.470 | 0.623 | 0.859 |
| shuffled CLIP (any K) | 0.12–0.15 | 71–73 | 0.04 | 0.52–0.55 | 0.47–0.50 |
| nearest training shape by CLIP | 0.0675 | 24.8 | 0.514 | 0.576 | 0.833 |
| category medoid (true label) | 0.0610 | 24.3 | 0.528 | 0.500 | 0.854 |
| oracle fit, K = 1 / 2 / 3 / 4 / 8 | 0.083 / 0.051 / 0.035 / 0.028 / 0.016 | 14.5 / 7.2 / 3.5 / 2.2 / 1.2 | 0.38 / 0.57 / 0.81 / 0.93 / 0.99 | 0.75 / 0.81 / 0.91 / 0.92 / 0.98 | — |

- Two boxes from CLIP match 8192-point diffusion on identification (rank 19.5 vs 20.9) and CD (0.048 vs 0.046 FiLM).
  Diffusion keeps an edge on top-5 (0.52–0.56 vs 0.47) and within-category 2AFC (0.65–0.68 vs 0.63).
- Predicted quality is flat from K = 2 to 8 while the oracle improves 6× in rank (7.2 → 1.2). More output capacity
  buys nothing: CLIP → shape is the bottleneck, not the shape representation (agrees with §2).
- Both beat CLIP retrieval and the label-using category medoid on rank and CD; shuffled input collapses to chance.

**Step B: boxes from EEG** (`runs/prim_eeg.sh`). Same box nets (trained on true training CLIP, 3 seeds × 4000 steps),
fed the headline single-trial late-fusion EEG readout (`lft`) instead of true CLIP. Scored against the same 100
shuffled-target null readouts as the FiLM headline, pushed through the same nets (seed-averaged).

| decoder on EEG readout | CD ↓ | rank /144 ↓ | top-5 | cat | within | across |
|---|---|---|---|---|---|---|
| diffusion FiLM (headline) | 0.0640 | 39.2 | 0.182 | — | 0.647 | 0.742 |
| 2 boxes | 0.0746 | 41.4 | 0.167 | 0.049 | 0.630 | 0.711 |
| 3 boxes | 0.0682 | 41.3 | 0.188 | 0.063 | 0.630 | 0.715 |
| 8 boxes | 0.0660 | 43.8 | 0.155 | 0.042 | 0.611 | 0.694 |
| nearest training shape by EEG-CLIP | 0.1255 | 52.0 | 0.174 | 0.118 | 0.549 | 0.653 |
| 3 boxes, 100 nulls (mean ± sd; best) | 0.107 ± 0.005; 0.095 | 71.6 ± 3.1; 64.0 | 0.036 ± 0.011; 0.067 | 0.014 | 0.50 ± 0.03 | 0.49 ± 0.03 |

- All three K beat all 100 nulls on every metric (p = 0.0099, floor). 3 boxes: rank z −9.9, top-5 z +14.
- **36 numbers per object match 8192-point diffusion from EEG** (rank 41.3 vs 39.2, top-5 0.188 vs 0.182; CD 0.068
  vs 0.064). Same pattern as on true CLIP: the output representation is not where performance is lost.
- Retrieval (pick the nearest training shape by the EEG readout) is clearly worse on rank and CD (52.0, 0.126) and is
  the only method whose within-category 2AFC does not beat its nulls (p = 0.12): generating a shape beats looking one
  up.
- Interpretable output: each object's EEG-decoded shape is 3 boxes (centre, size, orientation), which can be compared
  directly to the true boxes and shown on a slide.

## Geometry code: EEG → shape without CLIP (`scripts/geo_code.py`, `runs/geo_chain.sh`, `runs/geodiff_chain.sh`)

Target: per-object coarse geometry code. 16³ occupancy of the point cloud, Gaussian blur (1 voxel), sqrt, PCA on
training objects to 128 dims (99.6% variance), rescaled to the CLIP spread. Order- and sign-invariant, so a valid
ridge target. Same headline readout (`late_fusion.py --trials`, single trials, 3 streams), target swapped from CLIP to
the code; 20 nulls with the same shuffle seeds 0–19 as the CLIP readout.

- **EEG → geometry code:** test 2AFC 0.818 (val 0.815) vs nulls 0.503 ± 0.039. EEG carries coarse 3D layout directly.

**Geometry-conditioned diffusion** (FiLM decoder `geo_clip_pn_film_s0`, conditioned on [CLIP, code], trained on true
values; 5 samples, 100 steps).

| condition | CD ↓ | rank /144 ↓ | top-5 | within | across |
|---|---|---|---|---|---|
| true CLIP + true code (ceiling) | 0.0056 | 1.2 | 0.993 | 0.960 | 0.999 |
| true CLIP + mean code | 0.0598 | 54.4 | 0.115 | 0.544 | 0.639 |
| EEG CLIP + mean code | 0.0629 | 58.8 | 0.069 | 0.550 | 0.592 |
| **EEG CLIP + EEG code** | 0.0708 | **39.5** | **0.179** | 0.647 | 0.718 |
| its 20 nulls (same seeds in both readouts) | 0.120 ± 0.006 | 72.5 ± 3.2 | 0.030 ± 0.016 | 0.51 ± 0.02 | 0.50 ± 0.03 |
| *for comparison:* headline (EEG CLIP, CLIP-only FiLM) | 0.0640 | 39.2 | 0.182 | 0.647 | 0.742 |
| *mixed, not an EEG result:* true CLIP + EEG code | 0.0632 | 35.0 | 0.244 | 0.647 | 0.757 |

- Given the true code the decoder is near-perfect (rank 1.2): with this target the decoder is not a bottleneck at all,
  only the EEG readout is.
- The decoder leans almost entirely on the code: replacing it by the training mean drops even true CLIP to rank 54.4
  (worse than the CLIP-only decoder's 20.9). So "EEG CLIP + EEG code" is effectively an EEG-code-only result.
- **Two independent routes give the same EEG → 3D number:** semantic (EEG → CLIP → diffusion) rank 39.2 / top-5
  0.182, geometric (EEG → occupancy code → diffusion) 39.5 / 0.179. Beats all 20 nulls on every metric (p = 0.048,
  floor for 20; rank z −10.3). CD slightly worse (0.071 vs 0.064). No gain from combining, because the decoder ignores
  CLIP once it has the code.

**Block dropout: make the decoder use both** (`geo_drop_pn_film_s0`, `--block-drop 0.3`: during training the CLIP
block and the code block are each zeroed independently with p = 0.3; otherwise identical; `runs/geodrop_chain.sh`).

| condition | CD ↓ | rank /144 ↓ | top-5 | within | across |
|---|---|---|---|---|---|
| true CLIP + true code (ceiling) | 0.0093 | 2.2 | 0.929 | 0.915 | 0.990 |
| true CLIP, code zeroed | 0.0475 | 24.3 | 0.482 | 0.638 | 0.835 |
| true CLIP + EEG code | 0.0472 | 24.4 | 0.385 | 0.636 | 0.828 |
| EEG CLIP, code zeroed | 0.0678 | 38.7 | 0.156 | 0.658 | 0.725 |
| EEG code, CLIP zeroed | 0.0739 | 41.6 | 0.119 | 0.629 | 0.696 |
| **EEG CLIP + EEG code** | 0.0669 | **38.0** | 0.167 | 0.651 | 0.718 |
| its 20 nulls | 0.119 ± 0.006 | 72.4 ± 3.2 | 0.031 ± 0.014 | 0.50 ± 0.03 | 0.50 ± 0.02 |
| *for comparison:* headline (CLIP-only FiLM) | 0.0640 | 39.2 | 0.182 | 0.647 | 0.742 |

- Dropout worked as intended: the decoder now uses CLIP (true CLIP alone: rank 24.3, near the CLIP-only decoder's
  20.9; before dropout 54.4) at a small cost to the ceiling (2.2 vs 1.2).
- **Combining the two EEG readouts adds ~nothing.** Both: 38.0; EEG CLIP alone: 38.7; EEG code alone: 41.6; headline
  39.2. Top-5 and CD are not better than the headline (0.167 vs 0.182; 0.067 vs 0.064). One decoder seed, one set of
  samples: differences of ~1 rank are inside sampling noise. Beats all 20 nulls (p = 0.048, rank z −10.9).
- Adding the EEG code to *true* CLIP changes nothing (24.3 → 24.4) and lowers top-5: the EEG code carries no shape
  information the decoder can use beyond what CLIP already gives.
- **Reading:** the semantic and geometric EEG readouts are redundant. Whatever 3D information the EEG holds is already
  captured by the CLIP readout; an explicit geometry target reaches the same ceiling, not a higher one. Consistent with
  §2/§4: the limit is the EEG, not the target space or the decoder.

**Boxes from the EEG geometry code** (box nets trained on true training codes, 3 seeds × 4000 steps, `--cond geo128`,
input = EEG code readout, 20 nulls).

| decoder on EEG code readout | CD ↓ | rank ↓ | top-5 | within | across |
|---|---|---|---|---|---|
| 2 boxes | 0.0779 | 53.7 | 0.060 | 0.530 | 0.616 |
| 3 boxes | 0.0734 | 56.8 | 0.049 | 0.542 | 0.597 |
| 8 boxes | 0.0675 | 57.0 | 0.053 | 0.553 | 0.588 |
| nearest training shape by EEG code | 0.1034 | 42.3 | 0.153 | 0.597 | 0.708 |
| nulls (3 boxes) | 0.088 | 72.3 | 0.035 | 0.50 | 0.48 |

- Boxes from the EEG code are much weaker than boxes from EEG CLIP (rank 53.7–57 vs 41.3); several metrics do not beat
  all 20 nulls (e.g. within-category for K2, top-5 for K3, p = 0.14). Not a headline route.
- Retrieval by the EEG code beats retrieval by EEG CLIP (rank 42.3 vs 52.0, CD 0.103 vs 0.126): the code is a better
  shape-similarity space for lookup.
- **Ceiling: true code → boxes** (same nets, true test codes; 3 seeds, rank sd 0.2–0.6). K = 2 / 3 / 8: rank 6.9 /
  6.7 / 8.0, top-5 0.75 / 0.71 / 0.72, CD 0.023 / 0.021 / 0.022 (shuffled: 72–73). Far better than boxes from true
  CLIP (rank 19.5–20.3) and near the box oracle (7.2 / 3.5 / 1.2). Nearest training shape by true code: rank 2.0.
- So the box net can use the code; the weak EEG-code result is the readout. Under the same noisy input the box net
  degrades more than diffusion (rank 57 vs 41.6 with CLIP zeroed): it was trained on clean codes and is brittle to
  ridge-shrunk, noisy ones. With true inputs, code beats CLIP for shape (6.7 vs 19.7); with EEG inputs, CLIP wins (41.3
  vs 56.8): EEG recovers the semantic target better than the geometric one.
- **Noise-aware box nets do not fix it** (`runs/prim_na.sh`). Trained on cross-fitted EEG code readouts of the training
  objects (`late_fusion.py --crossfit 5`: each training object's readout predicted by a fit without it; same fusion
  and rescaling) instead of true codes. On the EEG test readout, K = 2 / 3: rank 55.0 / 55.0, top-5 0.076 / 0.063, CD
  0.082 / 0.078, vs clean-trained 53.7 / 56.8. Beats its 20 nulls on rank and CD (p = 0.048), not on every metric
  (category p = 0.10–0.14). K = 8 not finished (8 h Modal timeout). Caveat: the cross-fitted training readouts are
  noisier than the real val readout (2AFC 0.65 vs 0.82 at the same 2 trials per object; cause not yet traced), so the
  nets saw more noise than at test. Within that caveat: training on noisy inputs does not close the gap; the EEG
  code readout is the limit for boxes.
- **CLIP version is worse** (`runs/prim_na_clip.sh`, K = 3, 3 seeds, cross-fitted EEG-CLIP training inputs: 2AFC 0.80
  vs real val readout 0.93). On the EEG test readout: rank 49.1, top-5 0.090, CD 0.078, vs clean-trained 41.3 / 0.188
  / 0.068 (Step B). Still beats all 20 nulls on every metric (p = 0.048). Noisy training inputs pull the boxes toward
  the training mean; clean training plus a noisy test input works better. Noise-aware training is dropped for boxes.
- The cross-fit vs val gap (0.80 vs 0.93 CLIP; 0.65 vs 0.82 code) is plausibly fold models seeing 80% of the training
  objects plus val-selected ridge alphas favouring the val readout; not investigated further.

## Kernel ridge readout (`late_fusion.py --kernel`, `runs/kernel_lf.sh`, `runs/kernel_gen.sh`)

Is the linear EEG → CLIP readout leaving nonlinear signal behind? Same headline pipeline (12 people, single trials, 3
streams, late fusion, same reliability weights from linear CV) with each per-stream ridge replaced by RBF kernel ridge;
width (7 values × median squared training distance) and alpha (6 values) chosen per fit on val 2AFC. Decision rule
stated before the run: decide on val; run the FiLM decoder only if kernel wins on val.

| readout | val 2AFC | test 2AFC | 3D rank | top-5 | CD |
|---|---|---|---|---|---|
| linear ridge (headline) | 0.928 | 0.957 | 39.2 | 0.182 | 0.0640 |
| RBF kernel ridge | 0.942 | 0.938 | 46.2 | 0.157 | 0.0711 |
| kernel, 20 shuffled-target nulls | — | 0.512 ± 0.035 (max 0.576) | — | — | — |

- **Kernel won on val, lost on test and lost on 3D** (rank 46.2 vs 39.2, same FiLM decoder `bench_clip_pn_film_s0`).
  The val gain is selection optimism: 42 grid cells per fit vs 6 for linear, picked on the same 72 val objects.
- Many selected fits sat at the grid edge (widest width 16, smallest alpha 1e-3), where an RBF kernel is close to
  linear: no sign of usable nonlinear structure at this data size.
- Not run: the kernel readout's 20 null generations (Modal spend limit hit mid-run). Not needed for the conclusion:
  the real readout is already worse than the headline, and its CLIP-level readout beats its nulls by far.
- Conclusion: linear readout stays. Consistent with "data, not models, limits decoding" (Section 4).

## Paired bootstrap of the 3D comparisons (`n3d.identify --save-d`, `scripts/paired_boot.py`)

Per-object metrics recomputed locally from the saved generations (same subsampling seed: every mean rank reproduces
the reported value exactly). Resample the 144 test objects with replacement (gallery fixed, 10,000 resamples, same
resample for every condition, so differences are paired). 95% percentile CIs. Covers object-sampling variance only,
not decoder-training variance (seed pairs below show that). CD here is identify's 2,048-point CD (headline 0.069, vs
0.064 from the full-resolution eval).

Headline rank 39.2, 95% CI [33.2, 45.6]. Single-condition CIs are wide; the paired differences are much tighter:

| comparison (B − A) | Δ rank | 95% CI | p | Δ top-5 | p |
|---|---|---|---|---|---|
| FiLM seed 1 − headline | +1.3 | [−1.0, +3.6] | 0.28 | −0.004 | 0.86 |
| concat seed 0 − headline | +1.0 | [−1.5, +3.6] | 0.44 | −0.017 | 0.44 |
| concat seed 1 − headline | +2.1 | [−0.9, +5.1] | 0.16 | −0.004 | 0.83 |
| geometry route (EEG CLIP + EEG code) − headline | +0.3 | [−3.5, +3.9] | 0.90 | −0.003 | 0.94 |
| block dropout, both − headline | −1.2 | [−4.5, +2.0] | 0.48 | −0.015 | 0.62 |
| block dropout: both − CLIP only | −0.7 | [−3.1, +1.9] | 0.58 | +0.011 | 0.67 |
| block dropout: both − code only | **−3.5** | [−5.4, −1.7] | **0.0006** | +0.047 | 0.015 |
| kernel readout − headline | **+7.0** | [+3.8, +10.4] | **<0.001** | −0.025 | 0.36 |
| late fusion without `--trials` − headline | **+4.7** | [+2.3, +7.3] | **<0.001** | −0.021 | 0.33 |
| ensemble readout − headline | **+11.7** | [+4.8, +18.6] | **<0.001** | −0.038 | 0.29 |
| new person (zero calibration) − headline | **+26.6** | [+19.0, +34.2] | **<0.001** | −0.114 | <0.001 |
| ocular: EOG-regressed posterior − all channels (same pipeline) | +0.1 | [−4.5, +4.8] | 0.95 | +0.004 | 0.90 |

- **Replications are equivalent:** a second decoder seed or the concat architecture moves rank by 1–2 (all CIs
  include 0). That is the size of decoder-training noise; differences smaller than ~3 ranks are not interpretable.
- **The geometry routes tie the headline, now with CIs:** geometry + CLIP +0.3 [−3.5, +3.9]; block dropout −1.2
  [−4.5, +2.0]. Inside the block-dropout decoder the code adds nothing over CLIP (−0.7, n.s.), while CLIP adds over
  the code (−3.5, p = 0.0006). The "redundant readouts" conclusion holds, and CLIP is the stronger of the two.
- **Readout choices that lose are real losses:** kernel ridge, fitting without single trials, and the ensemble readout
  are all reliably worse in rank. These would survive a Bonferroni correction over the 17 non-box pairs
  (α = 0.003). So would the new-person cost and block-dropout "both vs code only".
- **Ocular control:** EOG regression costs nothing against its own all-channel readout (+0.1). The all-channel ocular
  pipeline (43.9) is the non-`--trials` fusion: its 3D generations are identical to `lf` (a determinism check). That
  explains its gap to the headline.
- **Top-5 is too noisy for these comparisons:** only the new-person and code-only differences reach p < 0.05. Rank is
  the metric to compare routes on.
- **Box decoders (Step B) vs the diffusion headline** (`scripts/box_boot.py`): saved box predictions from the EEG
  readout re-rendered and scored against prim_decoder's ground-truth subsample, with the headline rescored on that
  same subsample. Ranks reproduce the reported values exactly (41.4 / 41.3 / 43.8; headline 39.25). For the boxes,
  the 3 training seeds play the role of samples. So box per-object scores average over 3 nets, and diffusion scores
  over 5 samples from 1 net.

  | comparison (B − A) | Δ rank | 95% CI | p | Δ CD | p |
  |---|---|---|---|---|---|
  | 2 boxes − diffusion | +2.2 | [−0.8, +5.0] | 0.15 | +0.0055 | 0.07 |
  | 3 boxes − diffusion | +2.1 | [−0.9, +5.0] | 0.18 | −0.0009 | 0.79 |
  | 8 boxes − diffusion | **+4.5** | [+1.1, +7.9] | **0.009** | −0.0031 | 0.37 |
  | 2 boxes − 3 boxes | +0.1 | [−1.5, +1.7] | 0.91 | **+0.0064** | <0.001 |
  | 8 boxes − 3 boxes | **+2.5** | [+0.6, +4.3] | **0.007** | −0.0022 | 0.07 |

  2 or 3 boxes tie the diffusion decoder on identification (within decoder-seed noise, CIs include 0). 8 boxes
  identify worse (more parts, more ways to be wrong) while fitting the cloud slightly better (CD). 3 boxes beat 2 on
  CD, not on rank. Neither box difference vs diffusion survives Bonferroni over the now 22 pairs (α ≈ 0.0023), so
  "3 coarse boxes carry about as much object identity as the full point-cloud decoder" is the safe statement.

## Calibration of the permutation tests

The whole probe pipeline on pure-noise "EEG" with the real trial/participant structure (60 simulations × 100
permutations, 5 participants): false-positive rate at p < .05 was 0–6.7% for within-category tests and D2, 5% for
grand-averaged CLIP, and 10% (6/60) for the per-participant CLIP all-pairs test; extended to 200 simulations that test
is exactly nominal (10/200 = 5.0% at .05, 0.5% at .01). The tests are calibrated; main claims sit at p ≤ .001.

## Figures

`figs/probe_scaling_12.png`, `figs/probe_time_12.png`, `figs/probe_rsa_12.png`, `figs/tempgen_stat_12.png`,
`figs/tempgen_dyn_12.png`, `figs/typicality_12.png`, `figs/gen_ensemble_12.png`, `figs/gen_latefusion_12.png`, `figs/gen_latefusion_trials_12.png` (best: rank 39.7, top-5 16.7%), `figs/latefusion_time_12.png`, `figs/gallery_clip.png`; 5-participant versions without the `_12` suffix.

## Open

- Image-level appearance control needs the stimulus videos (`video_new` on the Hub), not downloaded.
- Montage: Neuroscan Quik-Cap 64 order from the first author (issue #2), supported by the data but not confirmed for the
  released arrays. Questions for the authors: exact order for all 12 subjects, FZ reference, cap model, normalisation.
