# Does a decoder use the correct object's input?

Keep the category, viewer, observation budget and generator noise fixed. Exchange the two predictions for a same-category pair and score both against the original targets. This CPU benchmark works with generated XYZ point clouds. A decoder can produce an attractive object of the right category while its surface is equally close to either sibling. The swap measures that distinction.

## Try the included example

From this directory, using a Python environment with NumPy, pandas and SciPy installed, run

```sh
python example.py /tmp/surface-pair-demo
python score_pairs.py /tmp/surface-pair-demo/manifest.csv /tmp/surface-pair-demo/clouds.npz /tmp/surface-pair-demo/results
```

The example samples straight and bent synthetic objects. Its tiny category count is intended to exercise the interface.

## Use your predictions

First choose disjoint within-category pairs without inspecting decoder outcomes. Use the same inference settings and starting noise for both members. The CSV has one row for every decoded output.

| Column | Meaning |
|---|---|
| category, pair, object | Stable identifiers. Each object belongs to one pair. |
| viewer, observation, seed | Identical values group the two predictions to exchange. For pooled viewers, use a single pooled identifier. |
| row | Zero-based index of this output in the prediction array. Use every index once. |

The compressed NumPy file stores these named arrays. Use numeric XYZ coordinates and Unicode strings for IDs.

| Key | Shape | Contents |
|---|---|---|
| object_ids | O | Unique object IDs covering the manifest. |
| targets | O × 2 × P × 3 | Two independent target surface draws in the same frame, disjoint from any points used to supply an oracle geometry code. |
| predictions | Q × M × 3 | Generated surface, already in the evaluation coordinate system. Q equals the manifest length. |
| baseline (optional) | Q × B × 3 | Reference surface for each target, e.g. a training-only category exemplar. Supply its information budget when reporting it. |
| swapped_inputs (optional) | Q × M′ × 3 | A second generator run for this target. Substitute its partner's EEG, and reuse this target's checkpoint, noise tensor, sampler steps, template and other inputs. |
| donor_ids | Q | Object ID of the substituted EEG for each swapped_inputs row. Provide both arrays together. |

The `swapped` rows compare already-returned outputs by exchanging which target they are scored against. This tests whether the two shapes can be assigned to the two targets. The `swapped_input` rows compare the two runs against exactly the same target. Use these rows for a claim about the effect of changing the decoder input. Both comparisons can agree when pair members share every other input and are processed symmetrically. Target-specific noise, templates or additional inputs can make them differ. Store the actual initial noise or its hash during generation so that matched noise can be independently checked. The scorer verifies donor identity from the manifest. Clouds alone cannot establish which noise or checkpoint produced them.

Use independently drawn surface points in consistent coordinate units. Keep centered and off-center conventions consistent across inputs. The native metric is the sum of mean squared nearest-neighbor distances in both directions. To compute the standardized metric, the evaluator centers each cloud, rotates into principal coordinates and gives each axis unit variance. It picks the three axis signs using projected quantiles on the alignment target, then measures error on the other target draw. It averages the two directions of this cross-fit. This allows reflection. Nearly tied axes, chirality and differences in sampling density limit the interpretation. A plane or line with zero variance along an axis is ineligible for the standardized evaluation.

The program exports per-target errors and a summary. Positive gain means the correct prediction has lower error than the indicated comparator. Assignment is the fraction of pairs for which summing the two correct errors beats summing the crossed errors, with half credit for ties and 50% chance. This two-object decision uses both predictions. The summary averages within pair, viewer and category before resampling whole categories. The default central interval is 97.5% over 20,000 bootstrap draws. Use `--confidence` and `--bootstrap-seed` to request the interval and RNG seed specified by your protocol. The interval conditions on the supplied categories and viewers. A single category has no category-bootstrap interval. Compare models on the same rows before interpreting a difference between them.

The CLI reproduced all 1,600 archived native and standardized errors in a balanced five-viewer, 80-object check with NumPy/SciPy on CPU. The fixture contains synthetic data only.

An additional 144-object diffusion replay reproduced 576 archived native errors across correct, exchanged output, substituted input and unchanged training medoid conditions. The largest discrepancy was below 1e−16. Summary interval endpoints are in absolute loss units; the percent column divides the paired gain by mean reference loss.
