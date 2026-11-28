# Score two-movie EEG assignments on both object panels

Unzip the kit. With Python 3, pandas and NumPy installed, run:

    python3 score.py baseline.csv

Each row of queries.csv identifies two EEG targets and two same-category candidate movies. Using your frozen encoder, score both possible assignments. For example, for EEG codes A and B and candidate movie codes C and D, compare similarity(A,C) + similarity(B,D) with similarity(A,D) + similarity(B,C). Choose the larger sum and use a fixed tie rule. Submit the movie assigned to A in column picked_movie_a alongside pair, following baseline.csv. The other movie is assigned to B.

Use object IDs only to locate the recordings and assets. Freeze the readout and predictions before inspecting grading.csv. The prior research used these same panels, so this is an open retrospective benchmark. Match the ten calibrated viewers and two observations per target per viewer where possible. Record the actual training objects, input budget, movie readout and checkpoint. Both targets and both movies are available jointly. A category classifier alone gives the same label to both candidates.

The scorer changes only assignment direction. Starting surfaces, movie edits and absolute edit sizes come from the archived pooled decoder. This isolates the value of a new assignment at matched edit size; it does not evaluate an encoder's proposed magnitude or a single-query decoder. The archive contains grading data and trial/object identifiers; recordings, weights and stimulus movies must be obtained separately.

Report both panels, including identity count and surface-error reduction versus the baseline, reversed assignment and unchanged surface. Each comparison reports its estimate and paired category-bootstrap 99% interval. Positive reductions favor the submitted encoder. The second point sample grades the same objects again. Baseline replay should yield 42/61 and 40/61 correct, with zero difference from baseline. For evidence of an improvement across these panels, require positive lower bounds versus baseline and unchanged on both primary panels and positive signs on both secondary samples. A new acquisition is needed for independent validation.

## Checking a checkpoint's object exposure

Before scoring a new encoder, collect the exact EEG-3D object IDs used for encoder fitting, readout fitting, normalization fitted on data, checkpoint selection and validation. Identify the checkpoint and the provenance of each list. Put each stage and object ID in a CSV with headers stage,object. Run:

    python3 check_overlap.py exposure.csv

The check lists exact matches to either test panel, excluded objects that need duplicate review, and unresolved IDs. A nonzero exit code flags these cases. Use split.csv for the benchmark assignment. Validation IDs are outside the test panels; document their use when comparing training budgets. A clean exact-ID check applies only to the declared rows. Missing stages, alternate asset identifiers, near duplicates, and undeclared exposure need separate provenance checks. A public checkpoint without a training or split manifest cannot be certified from weights alone.

## Starting with an encoder checkpoint

Export a NumPy NPZ with ids (one distinct string per object) and embeddings (viewers × objects × features). Use one frozen checkpoint or documented viewer-specific checkpoints. For each viewer and object, average the embedding vectors from its first two eligible records, using the same static/dynamic inputs your model normally accepts. Include every train, original and new ID in split.csv. Keep viewers separate. Record viewer IDs, trial selection and checkpoint exposure with the result. A single-viewer export uses a leading axis of length one and represents a different recording budget.

With the project's packed objects.json and clip_video.npy in PACKED_DIR:

    python3 assign_embeddings.py my_embeddings.npz PACKED_DIR my_choices.csv
    python3 score.py my_choices.csv

The adapter joins by object ID and standardizes EEG coordinates using fitting objects only. Each viewer gets one linear ridge map from 305 training embeddings to centered movie features, using the mean training Gram diagonal as its penalty. A constant viewer supplies zero evidence. The adapter sums viewer predictions with equal weights and chooses the assignment with the larger total dot product, breaking ties in favor of movie_1 for EEG A. Only the relative scores matter. It reads the supplied candidate movies at inference and has no dependency on the grading ledger or target meshes. This evaluates the supplied embeddings with a standard readout; the archived baseline also differs in viewer weighting. The private packed data and team checkpoint must be available to whoever runs the adapter.

For the project's Neuro-3D model, run its embed command with the paired roster and the exact participant order used for this export. The resulting embeddings.npz contains single-trial shape embeddings as well as separate outputs formed from averaged EEG. To match the two-record budget, use the trial export:

    python3 convert_n3d.py embeddings.npz PACKED_DIR two_records.npz --participants sub01
    python3 assign_embeddings.py two_records.npz PACKED_DIR my_choices.csv
    python3 score.py my_choices.csv

Replace sub01 with the exported viewer list in order. The converter checks that the train/test object lists match the paired roster and each viewer's object counts match the packed labels. For each viewer and object it averages the first two single-trial shape embeddings in export order. The project exporter iterates the unshuffled dataset and preserves packed row order within each viewer–object group. A separately reordered archive lacking trial IDs cannot verify this ordering. Keep the original export and run configuration. Exporting with a new split does not change which objects were used to fit a checkpoint. The exposure audit still applies.
