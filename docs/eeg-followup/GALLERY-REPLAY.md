# Reproduce the four-movie EEG result

Extract the archive, open its outer folder in a terminal, and run the following with Python 3 and NumPy installed.

```sh
python3 docs/eeg-followup/replay_gallery.py
```

Each CSV row gives surface error for one target under each control, measured on one point sample. “Peer” averages the errors obtained by exchanging the query for each of the three other objects' EEG queries. The program averages the four target losses per category and reports 100 × (1 − matched mean / reference mean). It resamples categories 10,000 times using the original panel-specific seed. Positive values favor the correct recording.

The primary matched-versus-exchanged estimates are 1.98% [0.55, 3.77] for 244 objects in represented categories and 0.04% [−1.11, 1.19] for 40 objects in omitted categories. Intervals are 99%. The second point sample grades the same objects and recordings again. It tests sensitivity to surface sampling. This archive verifies the arithmetic from saved losses. Recreating EEG predictions and grading surfaces requires the original models and data.
