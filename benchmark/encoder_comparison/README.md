# Compare an encoder with the existing EEG choice

Extract the ZIP into one folder. With Python 3 and NumPy installed, run the example:

```sh
python3 score.py baseline.csv
```

For your encoder, use queries.csv to align EEG recordings to each target and present the four listed candidate movies. Choose the highest-scoring movie per query with a fixed tie rule. Save a CSV with the same two columns as baseline.csv (query,picked_movie), then pass its filename to score.py. A head trained to predict only the 72 category labels needs a separate movie-matching readout: all four candidates share the same category. Fit that readout on development objects. A comparable input budget uses the same ten calibrated viewers and two records per viewer per target. Document differences in participants, repeats, split, and training data. Freeze predictions before consulting the supplied grading data. Target identifiers support local alignment and make this an open retrospective benchmark.

The existing encoder gets 87/244 identities correct. Its reduction versus itself should read zero. Each result lists percentage surface-error reduction followed by its paired 99% category-bootstrap interval. Positive values favor your choice. The exchange control grades each target against the three choices your encoder made for the other queries in its category. The unchanged control uses the starting category shape. The second sample grades the same predictions with different surface points.

Report the correct count, paired surface change versus the existing encoder, and counts of corrected identities improving and worsening the surface. This kit scores a supplied prediction file. It contains no recordings, movie features, encoder weights or training pipeline. Repeated tuning on these 244 objects makes the comparison exploratory.
