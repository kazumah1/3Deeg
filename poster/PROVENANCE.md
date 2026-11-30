# Poster provenance

Every number on `3Deeg_symposium_poster.pdf` / `.pptx`, mapped to its source line.

**Source of truth:** `SYMPOSIUM_RESULTS.md` in worktree `nice-transfer-tests-cd9a64` (working copy, 1050 lines, re-read 2026-11-30; lines 1–976 match commit b9c5cfc, lines 977+ are the uncommitted bootstrap and calibration sections). In the tables below, "L" means a line in that file.

Other sources are named where used:
- **TB**: `symposium-term-bank.md` in the shared notes folder.
- **AH**: `arch-research-handover.md` in the shared notes folder.
- **Script**: plotting code in `poster/scripts/`.

**Confirmed by the implementation session (2026-11-30):**
- The headline readout is the L380 row: CLIP 2AFC 0.959, category top-1 22.2%. The term bank's 20.8% is the older object-average readout (L379).
- 0.957 (L23, L455, L965) is the rerun of the same readout used for the null tests. The poster prints only 0.959, so the two are never mixed.
- The NICE / THINGS-EEG2 pretraining result is left off. Those datasets are out of scope for this project. They appear only as cited prior work in the literature review.

## Banner, Abstract, "at a glance" tiles

| Poster text | Value | Source |
|---|---|---|
| Share of the published gain over chance that comes from the protocol | ~85–90% | Derived from L66–70. Paper 5.91, clean (validation-picked) 1.97, chance 1.39: (5.91−1.97)/(5.91−1.39) = 87%. With the best-test-epoch runs, (5.24−1.97)/(5.24−1.39) = 85% and (5.58−1.97)/(5.58−1.39) = 86%. TB §5 and §9 also give "~85–90%". |
| Generated shape ranks the true object | 39.2 / 144, chance 72.5 | L16, L20 (chance), L27 |
| Beats all 100 nulls | 100/100 | L26–27 (p = .0099) |
| Category top-1, 72-way | 22.2%, chance 1.4% | L380 (3 streams, single trials); L277 and L325 (chance 1.4%) |
| 36 box numbers do as well as 8192 points | 36, 8192 | L849, L855 (3 boxes × 12 numbers); L823 (8192 points) |
| CLIP 2AFC (tile) | 0.959, chance 0.5 | L380 |

## Literature Review & Audit callout and chart (`figs/chart_audit.png`)

| Poster text | Value | Source |
|---|---|---|
| EEG-3D: 12 people, 72 categories × 10 objects, static images + rotating videos | 12, 72, 10 | L3–4; L107 (video stream) |
| ~500 training objects per person | 504 | L364 (504 object averages); L452 |
| Retrained encoder: 12 participants × 2 seeds, 200 epochs, 72-way | 12, 2, 200, 72 | L62; L72 (epoch 8 of 200) |
| Best test epoch, our split / paper split | 5.24% / 5.58% | L67 / L68 |
| Reported by Neuro-3D | 5.91% | L69 |
| Best test epoch, shuffled training labels | 3.62% | L67 |
| Validation-picked epoch, real / shuffled labels | 1.97% / 1.24% | L66 |
| Chance | 1.39% | L70 |
| All 12 people pooled into one encoder; no better than a linear readout | 2.6% | L72–73 |

## Process framing (2026-11-30, at Kazuma's request)

The poster is now framed as an ongoing project with a process-first story: banner tag "Ongoing project, preliminary results", the Methods column "Our Research Process", "Preliminary Results & Discussion", "In progress: next steps", "Ongoing Work & Scope". The Google Slides copy was edited in place to match.

| Poster text | Value | Source |
|---|---|---|
| Abstract, "Process first": audited the benchmark before building on it | ~85–90% | Same derivation as the banner row above (L66–70) |
| Predict, then test: scaling prediction locked before downloading participants 6–12 | 0.851 predicted, 0.842 observed | L119–120 |
| Replicate: second seeds and architectures | — | L31, L1002–1003 |
| Replicate: held-out participants | — | L97–98 (analysis fixed on sub01–05, tested on sub06–12); L613–623 (new person) |
| Replicate: held-out categories | — | L549–550, L572–574 |
| Bootstrap CIs, Bonferroni across comparisons | — | L977, L985; L1007–1009 |
| Correct ourselves: channel-order guess was wrong; re-ran the channel-based controls; withdrew two earlier conclusions | 2 | L700–706 (montage correction, rerun); L756–759 (video-window caveat was an artifact; rank-48.0 cost withdrawn). The withdrawn numbers themselves stay off the poster. |
| Abstract "the signal is category-level" | — | L94, L98, L269–272 |

## Methods

| Poster text | Value | Source |
|---|---|---|
| 12 people, 64 channels, 72 categories × 10 objects (in "Audit before building") | 12, 72, 10 | L3–4 |
| 64 channels | 64 | L128 ("29/64"); L715 (63 non-flat channels plus the flat reference, L723) |
| Train 504 / validate 72 / test 144 (72 same-category pairs) | 504, 72, 144, 72 | L4 (variants 00–06 / 07 / 08–09; 144 objects, 72 sibling pairs); L971 (72 validation objects) |
| Nulls: shuffled targets through the identical pipeline, 10–100 refits | 10–100 | L22–27, L329, L752 |
| p floor = 1/(N+1) | — | L27 (".0099, the floor for 100"); L191 (1/21, 1/11); TB §5 |
| Calibrated on pure noise: 5.0% false positives at p < .05 | 5.0% | L1039 (10/200 = 5.0%) |
| Chance levels (now shown on the charts, tiles and table rather than a Metrics bullet): CLIP 2AFC 0.5; category 1.4%; rank 72.5; top-5 3.5% | 0.5, 1.4%, 72.5, 3.5% | L20; L277 |
| 12 people × 3 streams (image, video onset, full) | 3 | L310 |
| 36 linear maps to CLIP, fit on single trials | 36 | L310 (36 ridges); L364–373 (single trials) |
| Late fusion: z-scored predictions weighted by reliability | — | L294–295 |
| FiLM point-cloud diffusion → 8192 points | 8192 | L823 |
| 3 oriented boxes = 36 numbers (centre, size, 6D rotation) | 3, 36 | L816 |
| Decoders learn CLIP→shape from the true CLIP of the 504 training objects | 504 | L77; L816–817; L841 |

## Result 1: one decoder per brain (`figs/chart_fusion.png`)

| Bar | Value | Source |
|---|---|---|
| One ridge on grand-average EEG | 0.842 | L299, L356 |
| + Procrustes alignment (equal weights, full 320-d) | 0.848 | L357 |
| Per-person ridges, late fusion (equal weights) | 0.875 | L302, L359 |
| + reliability weights | 0.918 | L303, L359 |
| + single trials, 3 EEG streams | 0.959 | L380 |

Bars 1–4 use the static-image window (L293, L350, L364).

Caption: the selection-free bank (no validation choices) reaches 0.948 with category top-1 20.1% (L382, L475–477).

## Result 2: EEG → 3D (examples figure and table)

**Examples figure** (`figs/examples_diffusion_boxes.png`, script `scripts/fig_examples.py`):
- Diffusion panels use the concat-decoder predictions from the headline readout, `~/3deeg-runs/lf3t/pred_test_k5_s100_cf_lft.npz`. That file was identified as the concat decoder by matching per-object CD to `lf3t/gen/eval_test_k5_s100_cf_lft.json` (CD 0.0651, L391).
- Box panels use `~/3deeg-runs/prim_eeg/prim_k3_s0.npz` (seed 0 of the L849 run).
- Objects were chosen by a fixed rule: the 5th, 25th, 50th, 75th and 90th percentile of the per-object rank. Rank uses sample 0 and 1024-point Chamfer distance. The ranks only pick the examples and are not printed. Sanity check: the mean of these ranks is 39.8, against the reported 40.2 (L391).

**Results table:**

| Row | Rank | Top-5 | CD | Source |
|---|---|---|---|---|
| FiLM diffusion | 39.2 | 18.2% | .064 | L16, L393 |
| Concat diffusion | 40.2 | 16.5% | .065 | L17, L391 |
| 3 boxes (36 numbers) | 41.3 | 18.8% | .068 | L849 |
| Nearest training shape | 52.0 | 17.4% | .126 | L851 |
| Grand-average ensemble (prior best) | 55.5 | 12.6% | .079 | L19, L389 |
| 100 shuffled nulls | 71.9 | 3.4% | .110 | L27–28 |
| Chance | 72.5 | 3.5% | — | L20 |
| True CLIP (ceiling) | 20.9 | 55.6% | .046 | L823 (2048-point harness, L818) |

**Bullets:**

| Claim | Value | Source |
|---|---|---|
| Beats all 100 nulls; p = .0099; rank z = −9.9 | .0099, −9.9 | L26–27 |
| Rank 95% CI over test objects | 33.2–45.6 | L985 (paired bootstrap; per the implementation session, not committed upstream yet) |
| Four decoders (FiLM/concat × 2 seeds) at rank 39–41 | 39–41 | L36–39 |
| 36 box numbers match 8192 points | 36, 8192 | L855 |
| With true CLIP the decoders reach rank ≈21 | ≈21 | L823–824 (20.9 / 21.3); L445 (21.5) |
| True category alone reaches rank ≈24 | ≈24 | L265 (23.9); L269 |
| Within-category 3D detail is not recovered | — | L94, L98, L104–106; L269–272 |

**Immediate next steps:**

| Item | Value | Source |
|---|---|---|
| Confirm channel order with the dataset authors | — | L1049–1050; L706 |
| Null ranks track shape typicality | ρ = 0.85–0.89 | L510 (0.89), L526 (0.85) |
| Control image appearance using the stimulus videos | — | L1048 |

## Results 3 and 4: stress tests and controls

| Claim | Value | Source |
|---|---|---|
| Unseen categories: CLIP 2AFC | 0.939 → 0.833 | L549–550 |
| Fully zero-shot 3D | rank 52.5 vs null 73.3 | L572, L574 |
| New person, no calibration, others' decoders | 0.605 ≈ 200 own labelled objects | L621–623 |
| Seeds: reruns move rank by 1–2 | 1–2 | L1002–1003 (L989–991) |
| Channel order: Neuroscan ρ, 12/12 people, beats all 1,000 relabellings | −0.56, 12/12 | L719, L727–728 |
| Channel order: actiCAP ρ | −0.07 | L720 |
| 8 occipital channels vs all 64 | 0.968 vs 0.937 | L737–738, L754 |
| Eye-movement proxies regressed out | 0.971 | L740, L756 |
| Animals transfer best zero-shot | 0.911 vs 0.825 | L591–592 |
| All 9 animals held out together vs inanimate sets | 0.728 vs 0.752 ± 0.045 | L604 |

## Result 5: negative results and scaling chart (`figs/chart_scaling.png`)

| Claim | Value | Source |
|---|---|---|
| Deep encoder pooled over people | 2.6% | L72 |
| Contrastive encoder vs ridge | 0.830 vs 0.842 | L126 (adds nothing to fusion: L405–407) |
| RBF kernel: won on validation, lost on test and in 3D | rank 46.2 vs 39.2 | L965–966, L969 |
| Bigger ensembles | — | L241–252 |
| Noise-aware decoders | — | L138–139; L941–952 |
| Guidance for a new person | — | L676–680 |
| Category top-1 vs participants (1, 2, 3, 4, 6, 8, 10, 12) | 3.6, 5.1, 7.3, 8.8, 11.7, 14.6, 16.5, 18.8% | L497, L500 |
| "+1.4 points per person" | +1.4 | L502 |
| Category top-1 vs labelled objects per person (72 … 504) | 2.3, 4.6, 8.1, 11.6, 16.4, 18.1, 22.2% | L452, L456 |
| "Still rising at 7 per category" | — | L458–459 |
| Chance line | 1.4% | L277 |

## Future Directions & Scope

| Claim | Source |
|---|---|
| We claim: category-level and coarse geometry; transfers to new categories and people; visual cortex | L137 ("right coarse geometry without recovering identity"); L549–580; L621–623; L754–756 |
| We do not claim within-category 3D shape: those tests do not replicate | L94, L98, L104–106 |
| fMRI side-line found category and coarse 2D outline only | AH ("category + coarse 2D outline, not within-category 3D shape") |
| Scaling curves have not saturated | L494, L502, L458–459 |
| Shared multi-person encoder with per-person adapters | AH (tutor suggestion 2) |

## Deliberately left off the poster

- "fMRI tracks shape". Contradicted by the locked nulls (AH).
- Any claim of within-category 3D shape or object identity from EEG.
- The posterior-only 0.972 as a headline. It appears only as the base of the eye-movement control.
- The withdrawn actiCAP-based ocular results: the video-window caveat (0.817 → 0.741, L790) and the rank-48.0 cost (L805), both withdrawn at L756–759.
- THINGS-EEG2 rigid-alignment numbers from a teammate (L644). That is not our work.

## References

All references were checked against publisher or proceedings pages on 2026-11-30:
- Neuro-3D: CVPR 2025 open access, pp. 23870–23880.
- NICE: ICLR 2024 proceedings; full author list confirmed.
- THINGS-EEG2: NeuroImage 264, 119754.
- Classifier-free guidance: NeurIPS 2021 DGMs workshop; arXiv 2207.12598.
- Ridge regression: Technometrics 12(1), 55–67.
- FiLM: AAAI 32(1), 3942–3951.

CLIP, DDPM, PointNet, Procrustes (Schönemann; Gower), Nichols & Holmes, and Zhou et al. are standard citations. They were not re-fetched.
