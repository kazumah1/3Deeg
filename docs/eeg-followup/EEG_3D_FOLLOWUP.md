# Follow-up for the active 3D EEG project

Continue the existing EEG-to-3D research, preserving its code, data, checkpoints, results, and unfinished work. If I supplied RESEARCH_PROTOCOL.md, read it and apply EXISTING_PROJECT mode. Do not restart the project or replace current instructions.

My objective is to recover meaningful target-specific 3D geometry from EEG, including generalization to previously unseen objects. Preserve a direct EEG-to-geometry pipeline. Do not introduce a text, caption, or language-model intermediate into the reconstruction method.

## Establish the current project

Inspect the actual repository/notebooks and latest notes. Identify dataset/version, subject and object IDs, static/dynamic stimuli, repetitions, preprocessing, splits, learned encoders, geometry targets, decoder, conditioning mechanism, losses, checkpoints, and evaluation code.

Earlier context involved Neuro-3D/EEG-3D, point-cloud diffusion, FiLM conditioning, and possible heterogeneous primitive representations. A previously reported seen-object Chamfer improvement and poor unseen-object outputs are historical observations to verify against current artifacts. Do not assume those are still the latest results or that any unrun comparison has a result.

State which current results support category information, object-specific information, geometric accuracy, or merely visually plausible generation. Preserve the distinction between a hypothesis and a measured finding.

## Investigate the central uncertainty

Determine how much useful target-specific geometry the EEG supplies beyond category and decoder priors, and where the bottleneck lies: EEG representation, geometry target, conditioning, decoder capacity, data split, or optimization.

Use recursive literature research, alternative hypotheses, controlled implementations, and independent checks. Choose the smallest informative test and execute it before proposing a large redesign. Continue through evidence-producing cycles within the available resources.

Potential tests to prioritize according to the actual project:

1. Freeze reproducible current baselines. Separate seen-object performance, unseen-object performance within known categories, and unseen-category claims.
2. Audit splits by underlying object identity. Keep its repeated trials, views, and relevant stimulus variants together for an unseen-object claim. Audit subject/session overlap and near-duplicate objects. State separately what every split establishes.
3. Inspect the geometry decoder's pretraining data. EEG held out for an object is not the same as the entire system never having seen its geometry. Preserve legitimate pretrained baselines, but label access and generalization accurately.
4. Compare correct EEG with zeroed, shuffled, and same-category alternative EEG using identical diffusion noise and matched sampling randomness. Match subject/session and nuisance factors where feasible. A changing output shows sensitivity; useful conditioning requires correct EEG to improve correspondence to the particular target.
5. Include unconditional and training-derived category-template or retrieval controls when relevant. Distinguish deployable predicted-category controls from ground-truth-category diagnostic oracles. Never present privileged labels as an inference-time baseline without labeling them.
6. Test within-category geometry, where category labels alone are insufficient. Investigate whether gains track real proportions, parts, or shape details rather than category-average appearance.
7. Use geometry-only reconstruction or oracle-fitting experiments to measure the ceiling of a representation separately from the difficulty of predicting it from EEG.

## Compare representations carefully

The primitive direction includes heterogeneous representations such as cuboids, superquadrics, Gaussian ellipsoids, medial spheres, and suitable mixtures. Do not silently replace it with a single primitive family.

Before investing in a new primitive diffusion system, measure whether each representation can reconstruct the target shapes at a sensible budget and whether the relevant parameters are learnable from the available EEG representation. Consider small controlled tests first.

Retain the existing point-cloud/conditioning baseline where useful. Match model capacity, training data, tuning effort, and inference budget sufficiently to isolate the proposed mechanism. New conditioning mechanisms or a major decoder rewrite should follow evidence about the bottleneck.

## Evaluate and challenge

Use consistent coordinate normalization, scale, point sampling, and point counts. Report bidirectional Chamfer with its precise convention and both directional components where useful. Inspect whether a gain is caused by point density, collapse, alignment choices, or actual geometry.

Add another justified geometric diagnostic when it addresses an identified weakness of Chamfer; do not multiply metrics without a purpose. Report object-level distributions and uncertainty, representative successes and failures, and within-category comparisons.

Keep a final held-out evaluation separate from model selection. Disclose if earlier test results already influenced development. Fit learned transforms and build category templates using permitted training data.

For the strongest finding, rerun the decisive comparison and test the best alternative explanation. Preserve failed hypotheses and unresolved objections. Compare novelty against current primary EEG-to-3D and neural-conditioned generation work. A plausible 3D output or better average distance alone does not establish a neural reconstruction breakthrough.

## Develop my competence alongside the result

Keep a learning packet explaining:

- What the EEG encoder, geometry representation, conditioning mechanism, and decoder each contribute.
- Why the important split and control choices matter.
- The central inference behind the current claim and the closest prior result.
- The main alternative explanation and the evidence against it.
- One small reproduction task and two prediction questions, with answers separated.
- What I would need to explain to defend the result to a skeptical researcher.

Track generated explanations separately from demonstrated understanding. Let research continue while I work through the packet.

Use existing project records where possible. Maintain a concise brief, source/evidence ledger, exact reproduction instructions, learning packet, and checkpoint. Do not incur new charges, contact others, or publish without authorization.

Begin by reconstructing the latest evidence, identifying the most consequential uncertainty, and executing the smallest authorized test that can resolve it.
