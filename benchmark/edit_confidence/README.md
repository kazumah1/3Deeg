# Should the decoder apply its proposed edit?

For each object, the frozen EEG encoder has selected one of two same-category movie candidates. The selected movie proposes a 3D shape edit. A submission decides whether to apply that edit or return the unchanged category-average shape. Each query uses two recordings pooled separately over ten viewers. The category and candidate movies were supplied to the original selector. The task covers 122 evaluation objects in 61 categories from the same acquisition as the 122 calibration objects. The object IDs are disjoint across these panels.

With Python, NumPy and pandas installed, unpack the archive and run these commands from its folder.

```sh
python predict.py agreement decisions.csv
python evaluate.py decisions.csv
```

Use `ridge` or `always` in place of `agreement` to replay the other baselines. For your own method, use only calibration.csv and inputs.csv, then write a key,edit CSV with one row per evaluation key. Use 1 to apply the frozen edit and 0 to leave the shape unchanged. Positive scores represent percentage reductions in average symmetric squared Chamfer error. Each three-number result gives the estimate followed by the paired 99% category bootstrap bounds. The two point samples grade the same objects.

The first and second input columns are the dot-product margins from the two pooled occurrences, both oriented toward the movie preferred by the combined EEG. A negative value means that occurrence preferred the other candidate. The row key is for joining predictions only. The calibration benefit is the reduction in primary surface error relative to returning the unchanged shape. grading.csv contains evaluator-only surface costs. Freeze decisions before opening that file. This is an offline, open-grading package; distributing both files cannot enforce blindness. Repeated use of this previously studied panel supports method development.

**Reference outcome.** Agreement edits 81/122 and improves 2.64% over unchanged (−0.56 to +5.80%). A ridge model calibrated on the original panel using margin strength and disagreement edits all 122, exactly matching always-edit. It gives a 2.72% gain versus unchanged (−1.27 to +6.56%). Neither rule cleared the prespecified four controls. This comparison cannot establish whether richer neural inputs or independent calibration would help. Exact reference outputs accompany the package.
