# Four candidate movies and a frozen 3D surface decoder

A submission chooses one of four supplied movies of same-category objects for each neural query. Each movie leads to a different edit of the same category shape. The evaluator measures whether the chosen edit reduces held-out symmetric squared Chamfer distance. It can score a new identification method without rerendering meshes or rerunning a generator.

Install NumPy and pandas. In the extracted pilot bundle, run

```sh
python score_gallery.py inputs.csv.gz costs.csv.gz --output scores.json
python score_gallery.py inputs.csv.gz costs.csv.gz --predictions reference.csv.gz --output replay.json
```

To score a new model, retain the five key columns from the reference file and replace each pick with your zero-based candidate slot. Each query must have exactly one pick in 0 through 3. The default picks the highest of the archived four neural scores. The reference file contains those baseline decisions. To map new predictions to the four slots, use the candidate ordering in adapter.csv.gz. Its native query ID identifies the target. Keep that ID, the truth, evaluation costs, and other test queries outside the decision function. A person holding the response arrays can use the native IDs for the join after inference. Slot orders vary by gallery. These outcomes have already been inspected. Use an independent object panel for prospective model selection or confirmation.

The bundle contains 192 galleries across two acquisitions. The EEG panels contain 244 and 36 objects. Core contains 94 and 152 objects drawn from 13 categories per panel. Core objects can occur in overlapping galleries. All four rows in a gallery have a distinct correct answer, but each decision receives only one query. EEG evidence pools ten viewers and Core evidence pools four viewers.

Results report the estimate and paired 99% interval from 10,000 category bootstrap draws. Identification is reported as a fraction. Positive surface gain is a percentage reduction in category-balanced mean error. Compare the query with the unedited shape, a gallery-only rule, a timing-only rule and the choices made for the other three queries. Core also includes the choice made for the original matched partner. The oracle uses the correct movie. Each target has two draws of surface points from the same mesh. Neither the draws nor the repeated galleries represent independent acquisitions.

The four data files contain derived scores, target and candidate identifiers, reference choices and surface errors. The full study protocols and source-specific controls (including scrambled training for Core) accompany the research report. The evaluator scores choices among fixed edits. Training a new shape generator or establishing a physiological limit requires a different experiment.
