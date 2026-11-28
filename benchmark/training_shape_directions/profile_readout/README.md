# Reproduce the movie-to-profile and EEG-to-profile shape test

Extract this directory and run `python replay.py` with NumPy and pandas. The replay computes percent reductions in surface error and directional agreement, with 99% whole-category bootstrap intervals, from saved costs and cosines. It checks the size and structure of both object panels. No participant recordings, meshes, credentials or GPU are needed for the numerical replay.

The primary result uses 61 categories, panel “new” and surface sample “B”. Each source is scored separately. For the true-profile control the reference profile is measured on sample A when B is graded. The two point samples describe the same objects. The “profile” prediction passes through 91 spatial measurements. “direct” predicts the four coefficients from the five reference movie embeddings directly. “shuffled” averages costs over eight heads trained with randomized within-category movie-to-profile assignments. For agreement, a cosine of zero indicates perpendicular predicted and measured directions and one indicates perfect alignment.

The full research folder includes training, scoring and sealed prediction digests for reproducing the experiment with the original project inputs.

Run `python replay_outline.py` for the ten-view silhouette and candidate-assignment comparisons. The optical decoder requires NumPy and SciPy. Its fitted map contains the IDs and ordering of the five required training shapes for each known category. The map can be redistributed separately from the research clouds.

```python
import numpy as np
from outline_decoder import predict_pair

with np.load("outline-bank.npz") as bank:
    surfaces = predict_pair(bank, category, reference_ids, reference_clouds, outlines)
```

Use the exact fitted 2,048 training points in the released common coordinate frame. Outlines have shape (2, 20), containing ten widths followed by ten heights per video in orbit order, each divided by the frame dimension. The model returns two 2,048-point surfaces. Exchanging the two outlines exchanges the returned surfaces.
