# 3D decoding: team research update

**Kazuma · November 20, 2026**  
**Scope:** completed EEG/fMRI experiments, what they establish, and proposed next work. This update does not evaluate the team's latest fine-tuned checkpoint unless explicitly stated.

## Where the project stands

We have built a stronger evaluation framework and tested several ways to recover object geometry from neural recordings. **We have not yet demonstrated reliable held-out 3D shape decoding that improves on strong category-based predictions and recording-swap controls.** Existing EEG embeddings outperform a small baseline in one comparison, but that is a narrower result than improved EEG-to-3D reconstruction.

The early fMRI findings looked more promising than EEG. Subsequent fresh-object tests and visual controls weakened that evidence. This does not show that fMRI is no better than EEG, or that either modality contains no shape information. It shows that the specific datasets, released features and readouts we tested have not cleared our criteria.

**Current direction:** finish a controlled evaluation of our current EEG checkpoint; pause open-ended tuning and larger generator training; consider a small measurement check on the Kamitani 3D fMRI dataset before deciding on a modality pivot. That new test is proposed, not already authorized or completed.

## What the tests are asking

| Question | Plain-language example | Evidence needed |
|---|---|---|
| Category decoding | Can the model tell a guitar from a chair? | Validation-selected category top-1/top-5 accuracy. Top-1 chance for 72 balanced categories is 1.39%. |
| Instance/shape information | Can it distinguish two different guitars? | Within-category identification or geometry prediction on objects excluded from training. Two-way assignment chance is 50%. |
| Useful neural contribution | Does the recording improve the output? | Correct recordings beat a fixed category prior and same-category recording swaps under the same evaluator. |
| Measurement reliability | Does the same object's response repeat? | Match independent repeat groups, ideally across separate acquisitions. Repeatability alone does not establish geometry. |
| 3D specificity | Is the association more than visible outline/appearance? | Visual controls, or stimuli designed to vary depth while controlling outline. Current controls are incomplete. |

A **category medoid** is one representative shape chosen from training objects without using the test recording. A **same-category swap** replaces one object's recording with another object's recording while keeping category fixed. **Chamfer distance** measures mismatch between point clouds; lower is better. A **rank association** asks whether larger neural differences accompany larger geometry differences; it is not reconstruction accuracy.

## EEG: completed work and results

| Experiment | Main result | What it points to |
|---|---|---|
| Visual pipeline sanity check | Three small visual-retrieval runs reached **69.44–73.61% within-category identification**; shuffled-label controls were near pairwise chance. | The evaluator can detect useful stimulus information. This is a visual positive control, not neural decoding. |
| Geometry pretraining and compact targets | Tested geometric targets and an occupancy autoencoder. The autoencoder's validation IoU was 0.533 versus PCA-32's 0.568; a relational geometry teacher did not convincingly beat a shuffled teacher. | Learning a shape representation is feasible, but a better geometry representation has not yet produced a reliable neural-decoding gain. |
| Frozen 72-template bank: existing Neuro-3D embeddings vs compact EEG baseline | Existing embeddings: Chamfer **0.12369**, compact baseline: **0.13740**. Paired difference **−0.01371**, 95% interval **[−0.02593, −0.00225]**. The comparison against the fixed bank medoid remained inconclusive. | This was **experiment B**: reuse two feature sources with the same frozen bank. It was not a new improved encoder, and it did not establish individual shape recovery. |
| Same-category shape selection | Representative later checkpoint: Subject 01 identification **49.31%**, Subject 03 **47.92%**. Subject 01 Chamfer **0.09577**, swapped recordings **0.09596**, category medoid **0.06322**. Oracle geometry control: **0.02546**. | Candidate shapes contain useful headroom, but the EEG readout does not use it reliably. The category medoid remains stronger here. Subject 03 follow-up was selected after inspecting repeatability. |
| Repeat matching across five EEG subjects | Mean two-versus-two matching **52.08%**. Four of five participant intervals included 50% chance. Subject 03 reached **55.79%**. | Weak repeatability overall; one better participant does not establish a robust population result or 3D information. |
| EEG repeat differences vs mesh differences | Group geometry association **ρ = −0.045**, interval **[−0.133, +0.046]**. | No reliable evidence that the measured repeatable EEG differences track the tested geometry differences. |
| Transfer and conditioning controls | Partial NICE transfer did not establish a benefit. LaBraM geometry transfer failed to beat the medoid, swaps and random control. A separate fixed diffusion audit favored true visual conditioning; EEG did not beat its category medoid. | Neither a stronger pretrained model nor a generator should be assumed to solve the measurement/geometry problem. |
| Checkpoint-selection audit | On the same carved split, five-subject/two-seed mean top-1 was **2.22%** at validation-selected epochs versus **5.56%** at best-test epochs. Shuffled-label test-selected maxima averaged **3.68%**. | Test-selected peaks can look persuasive without generalization. These are selection-policy comparisons, not a clean reproduction or refutation of the paper's number. |

**Interpretation:** results are less promising for immediate, robust EEG-to-3D gains than the initial embedding comparison suggested. They support a careful characterization of what current models can and cannot recover. They do not justify declaring the dataset inherently unusable or treating the current team's checkpoint as already tested.

## fMRI: why the early positive result changed

| Follow-up | Main result | Implication |
|---|---|---|
| Original cached fMRI-Objaverse association | Initial geometry correlations were approximately **0.271 / 0.201** for Subjects 01 / 06. | Encouraging starting observation, requiring generalization and appearance controls. |
| Locked 96 fresh objects | Neural correlations fell to **0.067 / 0.017**; neither passed its decision criterion. | The original association did not generalize convincingly. |
| Locked fresh guitars/skateboards and encoder alternatives | Clean raw ridge correlations **0.009 / −0.272**. Additional transfer and small CPU encoder comparisons did not establish a successful route. | Selecting initially strong categories did not rescue generalization. More encoder complexity has no demonstrated payoff yet. |
| Visual controls | Original neural correlations fell to **0.106 / 0.042** after joint visual adjustment. On fresh objects, silhouettes still tracked geometry strongly (**ρ = 0.640**) while neural associations stayed weak. | Appearance can explain part of an apparent shape association. The mesh benchmark still contains visible geometric variation. |
| Core silhouettes and release integrity | Basic silhouette readout improved over category averages by **7.03% / 5.75%** for Subjects 01 / 02; Subject 06 failed, including after excluding **72 duplicate training IDs**. After outline normalization, only Subject 01 met the primary within-subject rule; the expanded correction did not support both required tests in any subject. | There is some positive outline information, but robust size-independent replication is limited. Outline decoding is not 3D recovery. Duplicate groups did not contain test objects or cross train/test. |
| Core exact meshes, Subjects 01 and 02 | All **104 test objects / 13 categories** had exact mesh members. Visually adjusted mean associations: **−0.053 / +0.026**; Holm-adjusted p **0.794 / 0.735**. | Neither subject established the locked geometry association. Mesh access is now resolved; outcome weakness is not simply missing mesh coverage. |
| Small raw-scan repeat pilot | Three objects: whole-mask matching **1/3**, independently chosen visual-network ROI **0/3**. Acquisition-clock origin remains unresolved. | The pilot failed its expansion rule. Pause this raw protocol; do not search for a favorable lag using outcomes. This tiny test cannot establish the modality's overall quality. |

Subjects, stimuli, feature sources and endpoints differ across rows. These numbers should not be pooled into one accuracy score. The Core geometry summary uses compact descriptors; it can miss topology and local shape differences. Visual adjustment is not exhaustive.

## Better-dataset candidate: Kamitani 3D fMRI

A CPU readiness audit found a more useful experimental design: visual-region labels, repeated presentations, rendered/artificial shapes, and stereo/outline controls. For Subject 01, metadata indicates **2,000 natural training objects × 3 presentations** and **80 natural test objects × 8 presentations**. The processed HDF5 row counts support separate response rows, which would permit a stronger repeatability check.

**No neural result has been reproduced yet.** The processed label mapping still needs decoding; run/session correspondence and shape-autoencoder pretraining exclusions remain unverified. We must verify stimulus-grouped folds rather than copy run-number folds. This is a promising candidate design, not an established better decoder or automatic dataset switch. EEG/fMRI fusion also lacks a verified shared-object or subject mapping; concatenating these datasets would not itself create a paired multimodal system.

Proposed first gate: download only S1's natural-test processed file (~309 MiB), verify labels/repeats/ROIs/duplicates, then lock a cross-acquisition repeatability test before scoring. Only a successful measurement check would justify the larger training download and a bounded linear shape readout. No new GPU allocation is required for this initial gate.

## What the team should focus on next

### 1. Make the current checkpoint comparison reproducible

Collect **baseline and candidate** checkpoints/embeddings, participant IDs, object IDs, seeds, preprocessing, repeat averaging, training budget, and checkpoint-selection rule. Preserve both artifacts. Confirm which results actually correspond to these models.

**Deliverable:** one manifest and one matched table. Evaluate the same frozen test objects, with checkpoints/hyperparameters selected using validation only. Start with category top-1/top-5 and seed/subject spread. Do not tune toward an arbitrary target such as 10% accuracy.

### 2. Test whether any gain reaches shape information

Use one fixed shape bank or decoder for both feature sources. Keep category fixed; compare correct EEG, same-category swaps, and the category medoid. Include true-shape/visual conditioning as a positive control. Where repeats are available, add embedding-level repeat matching from independently separated repeats.

**Deliverable:** paired changes with uncertainty for geometric error and within-category identification. Category accuracy and geometry metrics belong in separate columns. Choose numerical success criteria and compute limits before inspecting new candidate outcomes. The prior benchmarks have been inspected already, so reusing them is a matched diagnostic, not a new untouched confirmatory test.

### 3. Let that result choose the training direction

- **Category improves; geometry does not:** report semantic decoding progress. Do not label it improved 3D reconstruction.
- **Correct EEG beats both the medoid and same-category swaps, with positive-control headroom:** replication becomes the priority; a bounded geometry-focused training proposal is justified.
- **No stable matched gain:** stop the current tuning sweep and consolidate the evaluation contribution. Consider the separately locked Kamitani measurement gate rather than scaling the current generator.

These are proposed priorities, not new training jobs. No experiment was launched while preparing this update. Any substantial compute should have an explicit scope and cost cap first; the earlier Modal balance should not be treated as a current balance.

## What is available to the team now

- **This update:** shareable findings and proposed evaluation contract; it does not assume access to Kazuma's local experiment folders.
- **Code/setup:** [HF migration branch](https://github.com/kazumah1/3Deeg/tree/codex/hf-packed-data) and [updated Colab pipeline](https://colab.research.google.com/github/kazumah1/3Deeg/blob/codex/hf-packed-data/colab/3deeg_pipeline.ipynb). Run only setup/data cells for a loading check; later cells train models.
- **Packed data:** [private Hugging Face repository](https://huggingface.co/datasets/kazumah/3deeg-packed), all 12 subjects plus shared arrays, **4.80 GB**. Local hashes/loaders passed; the user confirmed the full live Colab check. Each teammate needs authorized HF access and their own read token; never share a token in chat.
- **Important access limit:** the HF branch publishes setup, not the full local experiment suite or trained checkpoints. The detailed HTML overview, raw result files, locked protocols and evaluators remain local. Before assigning teammates to rerun those tests, publish a compact reproducibility bundle with the evaluator, exact split IDs, artifact manifest and result tables, excluding private/licensed data and credentials.

The highest-value immediate team output is a trustworthy baseline-versus-current-checkpoint table—not another broad search for a larger model. Current results remain useful research evidence even where the attempted improvements failed.
