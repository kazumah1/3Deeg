# Reproduce the training-shape calculation

Extract this folder and install NumPy, pandas and SciPy. Run `python replay.py` and `python replay_capacity.py` to verify the archived effects, intervals and coefficient agreement for the historical panel and the true-mesh control on the refit split. These commands need neither private data nor a GPU. A positive percentage means a reduction relative to the named comparison. Historical sample B is the primary disjoint grading sample.

## Use the compact decoder

```python
from decoder import TrainingShapeBasis

model = TrainingShapeBasis.fit(training_clouds)
coordinates = model.encode_pair(correct_predictions, sibling_predictions)
surface = model.decode(coordinates)
reversed_surface = model.decode(-coordinates)
```

Supply normalized clouds from the training part of one category, each with the same power-of-two number of sampled points in the same coordinate frame. A study using seven 2,048-point training clouds has up to six category-specific coordinates. Use matching generator noise for the two groups of predictions shaped (draws, points, 3). The category average and its basis can be reused for subsequent queries. The output coefficients serialize the shape relative to that particular fitted basis. Principal axes can change sign across numerical implementations, so save the fitted average and directions along with any coefficients intended for later decoding. EEG encoding and diffusion inference precede this output stage.

The exported pairs in coefficients.csv describe half the difference between the two objects' coefficient estimates for analysis. Raw participant arrays and trained diffusion weights are unnecessary for replaying the measurements. The source-check scripts that regenerate costs from the original project require the packed data and archived predictions.

On the historical diffusion panel, the six-coordinate EEG edit reduced surface error by 3.16% over the unchanged category average and by 7.14% over reversing its signed coefficients. These exploratory figures use the same fitted checkpoint, viewers and 144 historical objects. The fresh neural test awaits the object-disjoint diffusion refit.

[Direct four-coordinate readout](profile_readout/README.md) includes the fitted silhouette model and the EEG, movie and timing comparisons on both object panels.
