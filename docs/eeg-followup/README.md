# EEG-to-3D follow-up · 27 November 2026

[Explore the paired EEG swap result offline](../../benchmark/height_profiles/movies/gallery/walkthrough.html). Choose an object pair and a control to see how the two surface losses contribute to the full-panel result. The HTML file can be shared on its own.

[Open the offline visual overview](index.html). [Read the symposium claim and its relationship to prior work](SYMPOSIUM-CLAIM.md).

## Research brief and checkpoint

**Question.** Can the correct EEG recording move a training-derived category shape closer to the particular viewed object on a second object panel? The leading alternative is that category geometry, the presentation schedule or a few unusually easy categories explain the apparent benefit. The diagnostic supplies the known category and both EEG candidates.

**Input and model.** EEG-3D supplies images and rotating videos from known categories, recordings during viewing and corresponding point clouds. The refit uses previously calibrated EEG readouts to predict a 1,024-number movie representation. A PointNet denoiser learns on actual movie vectors and training meshes. During evaluation the EEG condition scales and shifts intermediate point features through FiLM. Five matched noise draws generate point surfaces. The difference between the two objects' proposed edits moves a training-only category-average surface in opposite directions for the two candidates. The target mesh enters at grading. No caption is generated. The frozen training budget is 30,000 updates from random initialization.

**Split and access.** In each of 61 known categories, five distinct objects enter denoiser training, one is reserved for validation, two belong to the original comparison panel and two belong to the second panel. Both comparison panels are excluded from denoiser fitting. The query pools two records in each of ten calibrated viewers (01–06, 08 and 10–12). The other two viewers were excluded for duplicate recordings. Both panels have a history in development with other analyses. The controlled test evaluates this fitted decoder on excluded objects with these viewers. New viewers, unknown categories, and possible upstream visual-pretraining overlap remain separate questions.

| Evidence | Status and implication |
|---|---|
| Published Neuro-3D model | The authors describe fusion of static/dynamic EEG and a colored point-cloud decoder. That establishes the relevant predecessor. Our diagnostic examines whether exchanging two recordings changes geometric correspondence within a known category with generation noise held fixed. [Paper, v3](https://arxiv.org/abs/2411.12248v3) |
| Historical EEG evidence | Local arithmetic replay recovered the original 10.17% adjusted-medoid swap result. A separate historical paired edit improved 3.40% over the stronger learned category average. Both use the original objects. [Replay and controls](../../benchmark/symposium_claims/README.md) |
| Breadth of the historical gain | 47/72 categories favored the correct recording on average, and 66/144 objects beat both the swap and the unchanged medoid. This is a follow-up on existing outputs. [Object-level analysis](../../benchmark/diffusion_swap/influence/README.md) |
| Visual positive control | Ten-view silhouettes improved the category surface on both object panels. This establishes measurable shape variation accessible in the stimulus. Two-box and direct EEG proportion edits missed their joint gates. [Claim ledger](../../benchmark/symposium_claims/claims.json) |
| Locked diffusion replication | The 30,000-step fit and all 122 evaluation pairs completed. Correct EEG gave +3.29% versus swapped EEG and −0.86% versus the unchanged average on the second panel. Both intervals crossed zero. The actual movie also missed the second-panel controls. The original-panel swap effect survived under this fit. [Full result and independent replay](../../benchmark/diffusion_replication/README.md) [Registered protocol](DIFFUSION-LOCK.md) |

**Resource checkpoint.** One authorized training call and its evaluation finished. Modal reported $3.04 for this app against the $7.56 estimate. The app stopped with zero active tasks. Output, log, split, and frozen inputs are under this project's ignored `runs/` tree. The original launcher retained its output address through a compatibility link. Its final checkpoint, all 122 forecast files, billing evidence and scoring outputs are inside this checkout. The study uses the existing single-coordinator layout. Peer review and human comprehension are unassessed.

**Reproduction from this checkout.** With NumPy installed, run the following from the project root. These recheck exported scores without cloud access. The first two were rerun on 27 November and recovered all historical draw comparisons and 28 registered comparison estimates and intervals, respectively.

```sh
python benchmark/diffusion_swap/replay.py --check
python benchmark/symposium_claims/replay.py --check
python benchmark/diffusion_swap/influence/audit.py
```

[Five-minute learning packet](LEARNING.md) · [Supplied project follow-up](EEG_3D_FOLLOWUP.md) · [Methodology](RESEARCH_PROTOCOL.md)

**Small geometry experiment.** On the 305 fitting objects, allowing each of two parts to be either a box or an ellipsoid reduced held-out point error by 0.92% over the best same-family two-part option (99% interval 0.41% to 1.51%). Both used target mesh points; this quantifies representation capacity. Predicting those parts from EEG remains untested. [Protocol, results and replay](../../benchmark/mixed_primitive_pilot/README.md)

**Independent checks and prior work.** An additional CPU audit joined all 720 packed object IDs to the locked split, matched the actual movie features by object across both payloads, and verified 17,280 distinct recording hashes per stream across the ten retained viewers. Run `.venv/bin/python docs/eeg-followup/check_inputs.py` to repeat it. [Input verification](input-verification.json)

Mind2Cloud compares coarse/fine diffusion against Neuro-3D with geometric distances, semantic identification, and single versus best-of-five summaries. Its Table 2 reports 51.68% average two-way identification across 12 subjects and 70.53% when choosing the best of five. Those estimands differ from our change in surface error under a fixed-noise, within-category EEG exchange. Absolute published distances also depend on sampling and normalization. The justified symposium contribution is the controlled attribution test and split audit. Priority for a method or a leading accuracy claim would require further evidence. [Mind2Cloud, Tables 1–2](https://arxiv.org/html/2609.13991v1)

Work on the MindSpace3D task separately predicts identity and orientation during rotation and studies multiview diffusion. Predicting camera angle could be meaningful in its own task while supplying little evidence about object-specific shape within our categories. An external study would need matched object identity, mesh access and grouping of repeated views to address our question. [Masclef and colleagues](https://proceedings.mlr.press/v282/masclef26a.html)

**Primitive follow-up decision.** Using the actual movie to decide between mixed and same-family parts gave +0.018% over a swapped movie and −0.045% versus a category-only decision. Both intervals included zero. The true mesh still supplied the part fits. This makes a dedicated EEG family-choice head a low priority for this design. [Movie test](../../benchmark/mixed_primitive_pilot/movie_gate/README.md)

**Can EEG tell which sibling is more elongated?** A linear property map trained on other categories correctly ordered 46/61 second-panel pairs from actual movie embeddings, 32/61 from EEG-derived embeddings and 24/61 from schedule alone. Only the movie cleared chance at the registered 99% interval. This identifies an interpretable visual target for testing EEG readouts. [Elongation experiment](../../benchmark/elongation/PROTOCOL.md)

**Fitting elongation directly to frozen EEG features.** With one training pair in each of 60 other categories, the direct head correctly ranked 36/61 second-panel pairs. Its four additional correct rankings over the earlier readout were inconclusive. The same-budget movie head also missed chance at the specified confidence level. [Protocol and paired comparison](../../benchmark/elongation/direct/PROTOCOL.md)

**From elongation ordering to a returned shape.** Even a correct ordering obtained from disjoint target-mesh points failed to improve the second-panel category average using a fixed principal-axis stretch. Property ranking remains a useful visual readout; this particular action lacks demonstrated geometry benefit. [Surface test and controls](../../benchmark/elongation/surface/PROTOCOL.md)

**Geometry target worth testing from stimulus pixels.** On 305 development meshes, two projected spans measured in four height bands improved a category surface 30.26% over unchanged, 29.45% over swapped profiles and 1.82% over a global-width edit. The last comparison isolates the incremental value of local widths under this rule. All three 99% intervals were positive. Actual movie extraction and EEG transfer remain separate milestones. [Design, results and replay](../../benchmark/height_profiles/PROTOCOL.md)

**Actual stimulus widths tested.** Measurements from four silhouette bands in ten views improved the learned category shape and beat swapped movies on both object panels. The second-panel advantage over whole-frame measurements was uncertain, and the existing fused visual method retained a lower mean error. Use this as an interpretable visual control. [Measured-frame results](../../benchmark/height_profiles/movies/PROTOCOL.md)

**EEG-assisted selection from two known candidates.** On the second panel the confidence-scaled optical edit reduced shape error by 2.78% versus unchanged, 6.57% versus exchanged EEG and 2.71% versus a calibrated schedule. Hard EEG selection performed similarly. A stricter post-result schedule-direction control with EEG-matched edit size left the direction-specific advantage uncertain. Both candidate movies were supplied. [Design, controls and replay](../../benchmark/height_profiles/movies/gallery/PROTOCOL.md)

**Viewer dependence of candidate selection.** Splitting the ten calibrated viewers into two disjoint halves gave 36/61 and 38/61 correct gallery assignments, with agreement on 33/61. Confidence-scaled editing cleared all three original controls in one half; the other half had favorable but uncertain gains. Neither half cleared the matched-size schedule-direction check. [Viewer split and exhaustive pool sensitivity](../../benchmark/height_profiles/movies/gallery/viewers/PROTOCOL.md)

**Single-target candidate identification.** Given only the target's pooled EEG code and two known movies, the decoder identified 75/122 second-panel objects (61.5%, 99% interval 52.5–70.5%). Four candidates gave 43/122 (35.2%, interval 24.6–45.9%). Neither gallery size established a surface advantage over the unchanged category shape. [Input-budget test and controls](../../benchmark/height_profiles/movies/gallery/single_query/PROTOCOL.md)

**Presentation-order sensitivity.** Single-query identification went from 75/122 to 70/122 after subtracting an estimated schedule contribution. That estimate increased held-out EEG-difference prediction error versus predicting zero. This leaves order confounding unresolved and does not establish the cause of the accuracy change. [Adjustment, validity check and scores](../../benchmark/height_profiles/movies/gallery/single_query/schedule_adjustment/PROTOCOL.md)

**Order variation in the release.** Four distinct row orderings cover the ten calibrated viewers. The largest ordering group identified 65/122 objects and the other five viewers identified 74/122. Their accuracy difference spanned zero. Every second-panel object changed release blocks between its two occurrences, enabling a within-viewer repeat audit if separate query codes are reconstructed. [Coverage and schedule-disjoint comparison](../../benchmark/trial_order/PROTOCOL.md)

**Within-viewer repeat test.** Reconstructing separate responses recovered the original 75/122 result when averaged. Where sibling order reversed, single-viewer identification was 48.5% on occurrence one and 52.3% on occurrence two. Neither 99% interval excluded chance. Retaining all ten viewers but splitting occurrences gave 67/122 and 70/122 correct. [Protocol, pooled comparison and costs](../../benchmark/trial_order/repeats/PROTOCOL.md)

**Matched training objects for direct EEG versus movie elongation.** With 300 objects per fold from other categories and identical elongation labels, movies ranked 46/61 second-panel pairs correctly; a ridge readout of the three raw EEG feature streams ranked 22/61. Its 99% interval included chance. The geometry-informed stretch had also missed its surface criterion, so further tuning on this panel has low priority. [Matched comparison](../../benchmark/elongation/matched/PROTOCOL.md)

**Transfer to categories omitted from fitting.** The rebuilt EEG readout reproduced 75/122 on the previous second panel. On 42 objects across eleven omitted categories it identified 23/42 movies, versus 21/42 using presentation order. The category-balanced EEG advantage was +6.8 percentage points (99% interval −6.8 to +25.0). Generalization beyond the fitted categories remains unresolved. [Locked comparison and object-level results](../../benchmark/held_category_gallery/RESULTS.md)

**Direct taper readout across recording orders.** On 61 sibling pairs, two mesh samples agreed on which object was relatively wider at the top in 51 cases, below the locked 90% threshold. The actual movie identified the greater taper in 33/61. EEG exceeded a schedule-only readout by one correct pair in each of two disjoint viewer-group directions. This target missed its measurement, visual and neural criteria. [Protocol and results](../../benchmark/height_profiles/cross_order/RESULTS.md)

**Width relative to height.** Mesh samples agreed on 595/610 development pair rankings. Applying the true relative proportions to the category shape reduced surface error by 8.57% (99% interval 4.16–12.71%). The rotating silhouette's width-to-height ratio ranked 47.54% correctly under native y. Selecting a shared axis on other categories produced 57.38% with an interval spanning chance. Verify mesh-to-stimulus coordinates before a neural fit to this property. [Development results and exploratory axis check](../../benchmark/aspect/RESULTS.md)

**Projected cloud versus rotating movie.** Coarse outlines identified the matching cloud in 87/305 five-sibling galleries (28.5%, 99% category interval 22.3–35.4%; chance 20%). All held-category fits preferred positive z up, 45-degree elevation. The tested orbit is an approximation; the next question is whether this visual correspondence yields a useful surface edit. [Examples, decision rule and controls](../../benchmark/aspect/projection/RESULTS.md)

**Frozen projection as a surface decoder.** Selecting a stretch from actual movie-outline differences increased second-panel surface error by 3.35% versus unchanged. Selecting from those same five actions with true surface error reduced error by 5.21% on disjoint grading points. The archived learned silhouette readout remains the stronger visual control. [Locked experiment and object costs](../../benchmark/aspect/projection/surface/RESULTS.md)

**What identification accuracy buys in surface error.** At 75/122 correct movie choices, independent placement of errors predicts a 0.65% increase in surface error. The actual choices reduced error by 2.72%, an uncertain 3.36-point placement advantage. The true movie supplied the better of the two edits on 77/122 targets. A nominal accuracy target would miss this decoder dependence. [Cost attribution and break-even estimate](../../benchmark/height_profiles/movies/gallery/single_query/error_cost/RESULTS.md)

**Can agreement between EEG repeats justify editing?** The frozen rule edited 81/122 targets with agreeing movie choices. It reduced error by 2.64% versus unchanged, with a 99% interval crossing zero, and was essentially tied with always editing. Calibrating the choice on the original panel selected always editing for every held category. [Locked agreement and abstention experiment](../../benchmark/height_profiles/movies/gallery/single_query/abstain/RESULTS.md)

**Portable edit-or-abstain benchmark.** A continuous margin-strength and disagreement model trained on the original panel chose to edit every second-panel object. The downloadable offline package reproduces the learned, always-edit and repeat-agreement references using only small derived tables. [Instructions and scoring](../../benchmark/edit_confidence/README.md) · [Benchmark ZIP](../../benchmark/edit_confidence/eeg-edit-confidence.zip)

**Surface transfer to eleven categories omitted from fitting.** On the 42 locked targets, the true mesh widths reduced error by 7.95% versus the unedited shape (99% interval 3.37–14.76%). The frozen optical mapping gained 0.72% (−2.16 to +3.29%); EEG selection gained 1.63% (−2.74 to +6.11%). The edit retains a measurable opportunity when its input is accurate. [Controls and results](../../benchmark/held_category_gallery/surface/RESULTS.md)

**Direction and size of width errors.** On the 21 locked omitted-category pairs, two mesh samples agreed on local width direction 96.6% of the time. The movie model agreed with the mesh on 59.7% and predicted changes averaging less than half the measured size. Supplying true directions and magnitudes together recovered 7.23 points of unchanged surface error. The paired comparison could not distinguish a dominant source of loss. [Model diagnosis and measurements](../../benchmark/held_category_gallery/surface/width_errors/RESULTS.md)

**Development test of width calibration.** With entire categories withheld from predictor and calibrator fitting, the existing optical model improved surface error by 3.48% versus unchanged. The separately calibrated model retained a 2.34% gain but missed the comparison with the existing model. Keep the original continuous visual readout. [Nested category test](../../benchmark/height_profiles/movies/calibration/RESULTS.md)

**Direct EEG to mesh widths.** In the 305-object category-holdout test, a direct neural ridge predicted local width directions with 53.34% agreement (99% interval 49.63–56.97%). The matched movie mapping achieved 61.37%. The EEG surface edit gained −0.22% versus unchanged and +0.21% versus schedule, both uncertain. [Direct readout and surface controls](../../benchmark/height_profiles/direct_eeg/RESULTS.md)

**Independent recording readiness.** The published MindSpace3D dual-stream design has 13 exemplars per category and six repeats, making object-disjoint geometry testing plausible if trial-to-mesh joins can be verified. Only six category units limit broad category inference. [Coverage checker, source audit and inference limits](../../benchmark/independent_geometry/README.md)

**Does EEG add geometry beyond the actual movie?** A separately trained EEG correction increased width-prediction MSE by 7.93% and changed surface error by +0.15% relative to movie only (99% interval 0.66% better to 1.04% worse). The combined decoder still beat unchanged by 3.34%, illustrating why the movie-only control is necessary. [Residual readout and matched controls](../../benchmark/height_profiles/direct_eeg/residual/RESULTS.md)

**Rotating versus static EEG and apparent outline variation.** Dynamic EEG ranked the ten-view summary above chance (59.5%), but the summary failed its alternate-grid reliability check and neither paired specificity contrast cleared zero. In a 13-pair follow-up, interleaved 20-frame grids agreed on 12 rankings versus eight for five-frame grids. [Study and dense-frame check](../../benchmark/orbit_variation/RESULTS.md)

**Dense orbit replication.** Increasing from five to twenty frames per interleaved grid raised development sibling-rank agreement from 44.6% to 94.8%. The dense measure also agreed on 59/61 separate evaluation pairs. On those objects the first stimulus frame predicted 44/61 rankings, dynamic EEG 29/61, and static EEG and schedule each 31/61. The rotation-specific EEG result did not transfer. [Development reliability, endpoint sensitivity and object-disjoint neural comparison](../../benchmark/orbit_variation/dense/RESULTS.md)

**Movie sampling and surface quality.** On 305 development objects, averaging 40 frames into ten aligned blocks differed by only +0.07% surface gain versus the ten-frame decoder. Aligned blocks improved over one frame by 1.87% and over object-specific circular shifts by 2.01%. Greater frame density helped measurement reliability in the orbit study; comparable evidence for improved surface editing was absent. [Matched surface test](../../benchmark/orbit_variation/dense/surface/RESULTS.md)

**Visual alignment on other objects.** With the target category withheld from mapping training, correct silhouette edits reduced second-panel error by 4.75% versus unchanged and 13.05% versus exchanging edits. Aligned movies improved 2.64% over circular shifts and 1.90% over the first frame alone, with both 99% intervals including zero. [Two-panel transfer and eight shift assignments](../../benchmark/orbit_variation/alignment_transfer/RESULTS.md)

**What the visual Chamfer gain means.** In the frozen second-panel experiment, correct silhouette edits reduced symmetric unsquared mean distance by 1.89% and median distance by 2.10% versus unchanged. Coverage F1 at 0.05 radius changed by +0.30 percentage points (99% interval −0.81 to +1.45). Report the result as improved geometric proximity. [Surface metric audit](../../benchmark/orbit_variation/alignment_transfer/coverage/RESULTS.md)

**Distance sensitivity of the candidate-assisted EEG result.** The confidence-scaled edit reduced ordinary symmetric surface distance by 1.20% versus unchanged, 2.90% versus reversed EEG and 1.17% versus calibrated schedule. At the same EEG-provided edit size, its advantage over schedule direction remained uncertain (+1.23%, 99% interval −0.04 to +3.46%). Close-match coverage was inconclusive. [Locked metric audit](../../benchmark/height_profiles/movies/gallery/coverage/RESULTS.md)

**Which cases distinguish EEG from recording order?** At matched edit size, 39/61 assignments returned identical shapes. EEG selected the correct identity on 13/22 disagreements and the lower squared-distance shape on 15/22. Omitting mushrooms reduced the overall squared-distance gain from 2.32% to 0.40%. [Disagreement and influence analysis](../../benchmark/height_profiles/movies/gallery/direction/RESULTS.md)

**Balancing release order.** All 61 pairs supported five earlier and five later sibling observations across the ten viewers. EEG assigned 39/61 correctly versus 29/61 for schedule; the paired 99% difference included zero. Nearest rows without enforced balance yielded 42/61 at equal budget. Balancing also increased mean row separation. [Protocol, selected records and controls](../../benchmark/trial_order/balanced/RESULTS.md)

**Exact recording-choice sensitivity.** Averaging all 1,048,576 one-repeat choices per pair gave 61.78% paired EEG assignment accuracy (99% interval 50.52–72.49%). Restricting choices to balanced order gave 61.24% (49.84–72.02%). Neither beat schedule or unchanged shape with reliable bounds. The disjoint complement of the 42/61 nearest-row selection identified 35/61 pairs. [Exact enumeration](../../benchmark/trial_order/balanced/repeat_choices/RESULTS.md)

**Independent study design sensitivity.** Five support and eight evaluation objects per published MindSpace3D category would yield 24 disjoint evaluation pairs. At 36% disagreement and a hypothetical 75% conditional EEG win rate, the favorable exact 1% direction test has only 5.7% sensitivity under independent pairs. [Proposed split and calculation](../../benchmark/independent_geometry/DESIGN.md)

**What do the two candidate movies contribute?** On the archived 61 pairs, EEG-assisted edits reduced surface error by 4.95% versus choosing a movie at random. Giving the decoder the correct movie identity yielded lower error still. The advantage over recording order remains uncertain. [Surface comparisons and replication scorer](../../benchmark/independent_geometry/surface/RESULTS.md)

**Does EEG help choose which way to edit?** With identical edit sizes, choosing direction by EEG reduced surface error by 3.40% versus random direction at the EEG-scaled size and 5.61% at full size. The direct comparison with recording order remained uncertain at both sizes. [Equal-size controls](../../benchmark/independent_geometry/surface/direction/RESULTS.md)

**Individual versus pooled decoding.** Nine of ten single viewers exceeded nominal chance on paired movie identification, but only four improved the hard-selected shape over leaving it unchanged. Adding viewers improved surface loss on average at each observed pool size. [Paired viewer additions](../../benchmark/height_profiles/movies/gallery/viewers/marginal/RESULTS.md)

**More people or more repeats?** At ten evaluation recordings per target, ten viewers × one recording produced 0.61% lower surface error than five × two (99% interval −0.30% to +1.66%). Both arms used calibrated viewers. [Equal-budget test](../../benchmark/trial_order/balanced/equal_budget/RESULTS.md)

**Paired decisions across release orders.** Two five-viewer groups with disjoint release sequences each assigned 35/61 pairs correctly. Neither reliably improved the surface over its own order-only predictions. [Group-specific schedule comparison](../../benchmark/trial_order/paired_groups/RESULTS.md)

**Within-viewer order reversal.** On 57 eligible pairs, the same viewers supplied observations in opposite sibling orders. Paired EEG assigned 38/57 correctly in one order and 29/57 in the other. Surface gains changed sign, missing the order-robustness criterion. [Matched reversal experiment](../../benchmark/trial_order/paired_reversal/RESULTS.md)

**Independent order-control readiness.** A trial-log audit now counts usable repeats in each sibling order for every observed viewer and locked pair. Six fair, independent rounds give a 78.1% chance of at least two observations in each direction. Actual trial logs are still required. [Design calculation and checker](../../benchmark/independent_geometry/order/README.md)

**Can we target categories where the movie edit previously worked?** Prior and new category gains had rank correlation 0.12. Applying the edit only in previously successful categories gave 0.45% higher surface loss than always applying it, with uncertainty spanning zero. [Category transfer test](../../benchmark/height_profiles/movies/category_transfer/RESULTS.md)

**Can two visual models cover each other's errors?** A target-informed choice between local movie widths and visual fusion gained 3.04% over always using fusion on the second panel. Choosing from the preceding pair's results missed the promotion criterion. [Cross-object model choice](../../benchmark/height_profiles/movies/model_choice/RESULTS.md)

**Do the EEG decisions transfer to another visual decoder?** Using the fused candidate edits gave 13.58% lower error than exchanging the same EEG decisions. Improvement over unchanged, schedule and the local-width implementation remained uncertain. [Matched fused-decoder test](../../benchmark/height_profiles/movies/gallery/fused/RESULTS.md)

**Fused edits across panels.** Correct EEG reduced surface error relative to exchanged EEG by 11.03% and 13.58% on the original and second pairs. Only the second-panel interval excluded zero. No fused contrast cleared its criterion on both panels. [Object-panel comparison](../../benchmark/height_profiles/movies/gallery/fused/panels/RESULTS.md)

**Who benefits inside each pair?** Against leaving the shape unchanged, both objects improved in 15/61 pairs, one improved in 37 and neither improved in nine. [Object-level distribution of the pooled effect](../../benchmark/height_profiles/movies/gallery/siblings/RESULTS.md)

**Can confidence guide abstention?** A fixed 75% cutoff kept 19/61 pairs, with correct movie assignment on 17/19 versus 23/42 skipped. The policy lowered surface loss versus unchanged but missed its criteria against always editing and random editing at equal coverage. [Paired confidence test](../../benchmark/height_profiles/movies/gallery/confidence/RESULTS.md)

**Does confidence transfer across panels?** At the fixed 75% threshold, 10/12 retained assignments were correct on the original panel and 17/19 on the second, with confidence fitted on the opposite panel excluding the query category. Probability-score improvements over a constant forecast remained uncertain. [Cross-panel confidence](../../benchmark/height_profiles/movies/gallery/confidence/panels/RESULTS.md)

**Recording order among high-confidence matches.** On the EEG-selected pairs the schedule rule got 7/12 and 14/19 right versus EEG's 10/12 and 17/19. The rules disagreed on just three and five pairs. [Direct paired control](../../benchmark/height_profiles/movies/gallery/confidence/panels/order/RESULTS.md)

**Four movies, all four queries available.** Joint EEG matching assigned 113/244 objects correctly (46.3%, chance 25%), versus 58/244 using recording order with the same one-to-one constraint. The gain over independent EEG choices had a 99% lower bound of zero. [Four-object matching](../../benchmark/height_profiles/movies/gallery/joint_four/RESULTS.md)

**Four-way identification versus surface improvement.** Joint assignment identified 26 more objects than independent EEG picks, but yielded 1.06% higher mean surface error. Its 0.63% gain over unchanged was uncertain. [Same-target surface grading](../../benchmark/height_profiles/movies/gallery/joint_four/surface/RESULTS.md)

**Why 26 more hits did not improve shapes.** Correcting 57 matches saved 2.09 percentage points of surface loss. Losing 31 correct matches cost 2.70 points; other changed guesses cost 0.45. [Assignment changes and their geometric costs](../../benchmark/height_profiles/movies/gallery/joint_four/surface/transitions/RESULTS.md)

**Four-way uncertainty-weighted surfaces.** Averaging the four candidate shapes with EEG weights reduced surface loss by 1.21% versus unchanged, 1.73% versus schedule weighting and 1.17% versus equal weights. All three 99% intervals excluded zero. Superiority to hard EEG selection remained uncertain. [Frozen blend test](../../benchmark/height_profiles/movies/gallery/joint_four/blend/RESULTS.md)

**Do the blend weights belong to the right object?** Matching each query to its own EEG weights reduced surface error by 2.00% versus exchanging weights within the four-movie gallery. The advantage over schedule ranking with identical weight magnitudes remained uncertain. [Weight exchange and rank controls](../../benchmark/height_profiles/movies/gallery/joint_four/blend/swap/RESULTS.md)

**Does the blend need the other EEG queries?** With one target's pooled EEG, matched input beat exchanged EEG by 1.98% and schedule weighting by 1.41%. Gains over unchanged and equal-weight shapes remained uncertain. [One-target access test](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/RESULTS.md)

**Four-movie blend in omitted categories.** In 40 objects from ten categories absent from fitting, matched EEG gave 0.04% lower error than exchanged EEG (99% interval −1.11 to +1.19%). The correct-movie edit also lacked a clear advantage over unchanged. [Cross-category transfer](../../benchmark/held_category_gallery/surface/four_blend/RESULTS.md)

**Where transfer breaks down.** Across 40 omitted-category objects, supplying measured widths and the correct identity improved shape error by 10.18% versus unchanged. The existing EEG weights failed to realize this gain even with the same measured candidate widths. [Privileged geometry diagnostic](../../benchmark/held_category_gallery/surface/four_blend/measured/RESULTS.md)

**Which widths transfer?** On 305 development objects, movie-based ranking reached 65% for coarse extent and axis balance but 51% for local deviations after removing those terms. None of the three direct EEG readouts cleared chance and schedule. [Width-component diagnostic](../../benchmark/height_profiles/direct_eeg/components/RESULTS.md)

**Does matching the height bands help?** Using equal-height mesh bands like the silhouette extractor yielded 51.64% local direction accuracy versus 50.98% for equal-point-count bands. The paired difference was uncertain. [Height-alignment diagnostic](../../benchmark/height_profiles/movies/height_alignment/RESULTS.md)

**Controlled views recover local widths.** With the same held-category ridge, normalized point-cloud projections yielded 74.26% local width-direction accuracy at zero elevation and 61.43% at 30°, versus 51.64% for actual movie measurements. [Known-camera positive control](../../benchmark/height_profiles/movies/height_alignment/projection/RESULTS.md)

**Do real outline profiles identify their source meshes?** The full movie profile retrieved 25.57% of corresponding meshes among five same-category candidates (chance 20%). Relative band shape alone reached 26.23%; adding bands to overall width and height had an uncertain incremental benefit. [Movie-to-mesh correspondence](../../benchmark/height_profiles/movies/height_alignment/projection/correspondence/RESULTS.md)

**Visual audit of correspondence.** Fixed matched and mismatched examples show visible orientation differences even for correctly retrieved meshes. The foreground boundary generally follows the object in these frames, with some missing fine detail. [Frame, mask and projection overlays](../../benchmark/height_profiles/movies/height_alignment/projection/correspondence/overlays/RESULTS.md)

**Does correcting camera roll help?** A shared rotation fitted on other categories reduced linked-profile distance by 35.24%. Five-way mesh identification increased from 78/305 to 91/305, with uncertainty spanning zero for the gain. [Held-category camera-roll test](../../benchmark/height_profiles/movies/height_alignment/projection/correspondence/roll/RESULTS.md)

**Does improved outline alignment transfer to local geometry?** Undoing the fitted camera roll on the 3,050 actual movie masks gave 50.49% local width-direction accuracy versus 51.64% without correction. [Held-category endpoint](../../benchmark/height_profiles/movies/height_alignment/projection/correspondence/roll/widths/RESULTS.md)

**An orientation-independent property.** Movies ranked within-category radial concentration above chance using silhouette profiles (61.64%) or embeddings (59.67%). Direct EEG ranked it at 49.84%. [Radial concentration test](../../benchmark/radial_concentration/RESULTS.md)

**Does radial concentration improve actual surfaces?** The silhouette-predicted radial edit reduced error by 0.94% versus unchanged and 2.15% versus exchanged silhouettes on held-category development folds. Direct EEG produced no clear surface gain. [Radial surface edit](../../benchmark/radial_concentration/surface/RESULTS.md)

**Radial edit on omitted categories.** Across 42 objects from 11 omitted categories, the silhouette-driven edit lowered surface error by 1.39% versus unchanged and 2.96% versus exchanged inputs. Both 99% intervals crossed zero. [Transfer results](../../benchmark/radial_concentration/surface/transfer/RESULTS.md)

**EEG selection of radial edits in omitted categories.** On 42 targets the frozen movie choice yielded 0.36% lower error than unchanged and 0.10% lower than schedule; neither advantage was established. [Candidate-assisted radial test](../../benchmark/radial_concentration/surface/transfer/eeg_choice/RESULTS.md)

**Can two movie readouts tell us when to edit?** Agreement retained 388/610 pairs and improved over randomly targeting the same number of edits. Always applying the silhouette edit still had the lower observed error. [Locked agreement test](../../benchmark/radial_concentration/surface/agreement/RESULTS.md)

**Does the movie indicate how much to edit?** A surface-cost model chose among three radial edit sizes on categories held out of fitting. It beat reassigning the same sizes by 0.218% and the unchanged shape by 1.184%. Its advantage over a common size and over the existing silhouette editor remained uncertain. [Edit-size test](../../benchmark/radial_concentration/surface/size/RESULTS.md)

**Team replay.** The [standalone four-movie score archive](four-movie-replay.zip) reproduces both panels, both surface samples and all archived comparisons using Python and NumPy. [Reading the output](GALLERY-REPLAY.md)

**How many same-viewer repeats exist?** All ten calibrated viewers have four distinct records per original target and two per second-panel target. This permits a four-versus-two comparison on identical original objects. [Coverage and locked design](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/individual/repeat_depth/READINESS.md)

**Four versus two repeats from one viewer.** On the repeat-eligible targets, matched surface error improved by 0.059% [−0.218, 0.324]. The registered improvement criterion was missed. [Locked readout](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/individual/repeat_depth/RESULTS.md)

**Can surface distances improve the final EEG choice?** Selecting among four proposed shapes by EEG-weighted surface distance changed 49/244 choices. Matched EEG beat exchanged EEG by 2.88%, but did not establish improvement over the top movie, equal weights, or unchanged shape. [Surface-aware selection test](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/weighted_medoid/RESULTS.md)

**Does the true mapping beat random complete assignments?** True EEG-to-target assignments had lower overall surface loss than all but 105 of 100,000 uniform relabelings. Preserving panel membership raised that count to 1,599. The complete target-by-donor costs and a NumPy replay are available in the [assignment benchmark](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/assignment_reference/RESULTS.md).

**Which part of the correct-movie gain came from identity?** Switching the EEG blend to its top movie increased error by 0.23% of the blend baseline. Supplying true identity with the same single-proposal decoder then reduced error by 5.93% of that baseline. Of 157 corrected identities, 98 improved the surface and 59 worsened it. [Paired accounting](../../benchmark/height_profiles/movies/gallery/joint_four/blend/one_target/assignment_reference/movie/RESULTS.md#where-the-570-difference-arose)

**Team encoder comparison.** The [standalone scoring kit](encoder-comparison.zip) grades a file of 244 four-movie choices against the existing encoder, exchanged queries and unchanged surfaces. The [instructions](../../benchmark/encoder_comparison/README.md) explain the required predictions and recording budget.

**A worked encoder-kit comparison.** Centered cosine matching changed 17 of 244 choices, increasing correct identities from 87 to 88 and giving 0.16% higher observed surface loss. The original matcher remains the reference. [Results and reusable prediction file](../../benchmark/encoder_comparison/cosine/RESULTS.md)

**Do geometric embedding directions drive the movie choice?** A linear movie readout ranked width differences at 59.67% across omitted development categories. Removing its eight directions changed only 7/244 EEG choices and left the correct count at 87. [Controlled width-direction removal](../../benchmark/encoder_comparison/width_directions/RESULTS.md)

**Could average object color explain the EEG choices?** Movie features ranked within-category mesh RGB at 70.85% across held-category development folds. Removing these three linear directions changed 12/244 pooled EEG choices, with an uncertain 0.059% surface-error increase. [Color ablation and controls](../../benchmark/encoder_comparison/color_directions/RESULTS.md)

**Controlled depth pilot.** A synthetic two-eye stimulus now changes the sign of its depth cue while preserving the outline and left-eye image. A pixel matcher recovered all prescribed shifts on 64 seeds. Display calibration, human perception and EEG remain untested. [Bench results and study-team decision](../../benchmark/controlled_depth/RESULTS.md)

[Research decisions and study-team question](NEXT-DECISIONS.md) connects the direct readout, candidate-assisted surface gains, transfer evidence and independent-pilot requirements.

**What if the target movie gallery is unavailable?** EEG-weighted expected-loss selection among five training meshes produced 67.69% higher error than the category average. The true movie under that selector still gave 37.47% higher error, although an evaluator allowed to use the target mesh lowered error by 41.12%. [Training-exemplar selection](../../benchmark/training_shape_directions/exemplar_selection/RESULTS.md)

**Can direct surface-cost training rescue mesh retrieval?** A movie-driven selector with the option of returning the average beat nearest-movie retrieval by 25.67% and exchanged movie choices by 9.47%. Its 1.37% gain over always returning the average remained uncertain. [Held-category development experiment](../../benchmark/training_shape_directions/exemplar_selection/visual_cost/RESULTS.md)

**Score an encoder on omitted categories.** The [40-object scoring kit](omitted-encoder-comparison.zip) supports hard movie choices under the same interface as the [244-object kit](encoder-comparison.zip). The frozen hard-choice baseline identified 11/40 and had 0.24% higher surface error than its exchanged queries (99% interval for lower error −2.67 to 1.38%). Supplying perfect identities reproduced the +0.84% visual point estimate versus unchanged. Both archives passed baseline and perfect-identity checks after extraction. This local roster differs in size from the 36-object portable pilot; membership correspondence remains unverified.

**Were useful shapes missing in omitted categories?** Choosing among four movie proposals using privileged target geometry improved over unchanged for 37/40 objects on disjoint grading points, whereas the correct movie proposal improved 21/40. [Proposal coverage and correspondence](../../benchmark/encoder_comparison/proposal_coverage/RESULTS.md)

**Can widths identify a better proposal than the movie's own edit?** On 244 represented-category targets, matching movie-predicted widths increased error by 4.81% relative to the linked movie proposal. The same rule with measured target widths reduced error by 2.87%. [Frozen movie-only selector and geometry control](../../benchmark/encoder_comparison/proposal_coverage/width_selector/RESULTS.md)

**What can calibrated outlines recover?** A privileged, known-camera slice-hull reconstruction on 305 development meshes reduced surface error by 43.48% versus two views and 68.14% versus a category average. Actual video camera calibration remains unverified. [Geometric positive control](../../benchmark/height_profiles/visual_hull/RESULTS.md)

**Do actual stimulus movies support the same reconstruction?** Using the correct movie reduced surface error by 4.11% versus a same-category movie swap, but produced 150.67% higher error than the category average. The movie hull missed the criterion for EEG transfer. [Actual stimulus movie experiment](../../benchmark/height_profiles/visual_hull/movies/RESULTS.md)

**Does camera elevation account for some movie mismatch?** Tilted mesh projections increased average outline overlap from 0.437 to 0.462 and won on 12/13 prespecified development movies. This single-fold, known-target check supports testing tilt in blind reconstruction. [Outline alignment diagnostic and visual example](../../benchmark/height_profiles/visual_hull/movies/alignment/RESULTS.md)

**Did a better 2D camera assumption improve 3D reconstruction?** Across 305 development objects, the 30° tilt produced an uncertain 0.57% surface-error reduction versus level. The correct movie beat a same-category swap by 5.10%, but its reconstruction still had 2.49 times the category-average error. Close this variant for EEG transfer. [Locked surface test](../../benchmark/height_profiles/visual_hull/movies/tilted/RESULTS.md)

**How widely did the paired EEG shape gain apply?** The correct EEG beat both controls in 33/61 category means. Mushrooms, sofas and knives supplied about two-thirds of the net improvement. Removing them left 1.06% lower mean error versus unchanged and 2.80% versus reversed EEG. [Category influence audit](../../benchmark/height_profiles/movies/gallery/influence/RESULTS.md)

**Can one pair identify promising categories for the next?** Cross-panel category ranks for gain over unchanged had correlation −0.10 (99% interval −0.43 to +0.26). The original panel's three largest contributors all fell outside the second panel's top three. [Paired category transfer](../../benchmark/height_profiles/movies/gallery/influence/transfer/RESULTS.md)

**What if EEG chose the right movie every time?** Holding the EEG-derived edit size fixed, true identity lowered surface loss versus unchanged on both panels (2.46%, 3.14%). The reduction attributable to correcting assignments was 2.00 and 0.36 percentage points. [Identity control on both panels](../../benchmark/height_profiles/movies/gallery/influence/identity/RESULTS.md)

**Should a decoder skip a shape edit when two viewer groups disagree?** This kept roughly half the edits. On both panels it missed the comparisons with always editing and with random editing at the same coverage. [Viewer-agreement policy](../../benchmark/height_profiles/movies/gallery/viewers/agreement/RESULTS.md)

**Can a teammate improve the paired movie assignment?** The [two-panel scoring kit](paired-encoder-comparison.zip) grades a frozen choice for each of 122 pairs at the existing EEG decoder's edit magnitude. The extracted kit reproduced the baseline and correct-identity references on both panels and both point samples. [Input instructions](../../benchmark/encoder_comparison/paired/README.md)

**Did a compact encoder trained directly on the packed EEG improve assignment?** The temporal-bin ridge readout assigned 32/61 and 31/61 pairs correctly, versus 42 and 40 for the reference. Its surface error was about 1% higher on each panel, with both intervals spanning zero. [Two-panel encoder comparison](../../benchmark/encoder_comparison/paired/temporal/RESULTS.md)

**Did retaining cross-electrode fluctuations help?** Full-record spatial covariance assigned 33/61 and 32/61 pairs correctly. Surface gains over power alone were uncertain on both panels, and covariance incurred 3.06% higher error than the existing decoder on the second panel. [Spatial EEG comparison](../../benchmark/encoder_comparison/paired/covariance/RESULTS.md)

**Does explicitly training within categories rescue the compact readout?** Category-centered EEG-to-movie training produced 30/61 and 32/61 correct assignments. It missed the direct surface comparison with ordinary temporal ridge on both object panels. [Controlled training comparison](../../benchmark/encoder_comparison/paired/within_category/RESULTS.md)

**Can the team start with frozen hidden-layer embeddings?** The [paired encoder kit](paired-encoder-comparison.zip) now fits a standardized movie readout on the 305 fitting IDs and generates prediction files from per-viewer object embeddings. With independently exported temporal-bin features from the packed EEG, the extracted kit reproduced all 122 archived temporal assignments exactly. A synthetic identity-preserving example also recovered both full panels after shuffling the embedding rows. These checks verify the adapter. A comparison with the team's fine-tuned weights still requires their actual checkpoint or feature export and exposure records. [Input format and commands](../../benchmark/encoder_comparison/paired/README.md#starting-with-an-encoder-checkpoint)

**Is the correct movie assignment geometrically optimal?** It supplied the better paired edit in 47/61 categories on each panel. Choosing direction with access to separate target points reduced error a further 0.23% and 0.36%. [Fixed-edit geometry diagnostic](../../benchmark/height_profiles/movies/gallery/influence/geometry_choice/RESULTS.md)
