# Independent surface-decoding replication readiness

## MindSpace3D

The published dual-stream experiment describes 11 participants, 78 distinct objects in six categories, 13 examples per category and six presentations per object per participant. An eight-second trial spans a complete rotation. The authors report randomized order. These counts describe that specific experiment; use the delivered trial table to establish actual usable counts. The described design could separate identity, category, angle and repeats for a paired local-width study. The paper gives no trial-level mesh join that we could verify from the article. [Study, section 3.1](https://proceedings.mlr.press/v282/masclef26a.html) · [MIT project](https://www.media.mit.edu/projects/mindspace3d/overview/)

**A statistical limit matters before requesting compute.** With six category units there are only 64 possible category sign assignments. Even six effects in the same direction give a minimum two-sided exact sign-test p-value of 2/64 = 0.03125. A 1% two-sided category-level sign test cannot succeed on this roster. More participants and repeats can sharpen inference for these six categories; claims across a broader category population remain limited. Lock the target population and the primary inference before scoring. All frames and repetitions of a held-out asset belong on the same side of a split.

The immediate dependency is a release-specific manifest that maps each EEG epoch to participant, trial, object, category and exact source asset. Asset orientation and rendered views are needed to interpret local widths, and recording-order logs are needed for the schedule control. Check byte duplicates first, then inspect geometry and orientation. Derive any coordinate conventions using development assets. Keep mesh access on the evaluator side for held-out targets. A movie-driven positive control and exchanged-EEG comparison can then share target objects and grading points.

Run the local metadata check with `python coverage.py path/to/trials.csv`. Required CSV columns are participant, trial, category, object and mesh. Trial IDs must uniquely identify epochs within a participant (include session/run in the ID when necessary); mesh paths are relative to the manifest. It reports missing participant/object cells, repetitions per cell, category coverage and objects sharing identical mesh bytes. This checks the submitted mapping's consistency. It cannot verify stimulus provenance, geometry near-duplicates, or epoch segmentation. A synthetic three-trial check exercised missing cells, identical assets and duplicate trial rejection. No MindSpace3D recordings or source meshes were scored.

## Other recordings

RealObjectsEEG provides EEG during viewing of physical objects and matched planar images. Its stimulus event codes distinguish object and display format. This offers an independent control for physical versus pictorial viewing, but the published dataset description does not establish access to calibrated surfaces for those items. The evidence supports a display-format experiment while exact-mesh scoring remains unverified. [Dataset descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC6446127/)

THINGS-EEG2 has highly repeated natural images. Published EEG analyses already address perceived object size, retinal size and inferred depth, including background controls. This is relevant prior art for visual-property decoding. A matched local 3D-width or surface-error claim would require an independent image-to-asset linkage beyond these studies. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771828/) · [Size and depth study](https://doi.org/10.7554/eLife.98117)

[Independent-pilot split and sensitivity calculations](DESIGN.md) translate the reported inventory into 24 disjoint evaluation pairs and quantify what a matched-size schedule-direction comparison could resolve.

[Continuous surface scoring and archive verification](surface/RESULTS.md) compares EEG with both random movie selection and access to the correct movie.

[Six-record allocation design and access check](REPEAT-BUDGET.md) describes how the independent study could compare six repeats from one viewer with one repeat from each of six viewers while matching the exact observations used across allocations.
