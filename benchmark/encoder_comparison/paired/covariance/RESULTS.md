# Electrode covariance did not improve the paired surface decision

Using the same 305 fitting objects, ten viewers, trial count, linear movie target and fixed edit magnitudes, we replaced temporal bin means with normalized spatial covariance. A second encoder used relative power at each electrode alone. Each model made one frozen assignment for each same-category movie pair.

| Primary panel | Correct pairs (covariance / power / reference) | Covariance error reduction vs reference | Covariance error reduction vs power |
|---|---|---|---|
| Original | 33 / 31 / 42 out of 61 | −0.85% [−2.77, +1.11] | +0.57% [−1.50, +3.43] |
| Second | 32 / 35 / 40 out of 61 | −3.06% [−6.50, −0.54] | +0.84% [−3.46, +6.72] |

Brackets give paired 99% category-bootstrap intervals. Neither panel showed a reliable advantage for including cross-electrode relationships. On the second panel, power alone got three additional assignments right but produced slightly higher mean surface error than covariance. The surface difference between these two alternatives was uncertain. The reference achieved lower second-panel error than either alternative. Covariance also missed the unchanged-shape comparison on both panels.

Keep the existing paired reference. This test used full-record broadband, time-centered, trace-normalized covariances. It does not establish a limit for all spatial or time-resolved EEG models. Run the shared temporal runner with --features covariance and --features power, then compare.py, to reproduce the ablation.

[Registered method](PROTOCOL.md) · [Covariance results](results.json) · [Power control](power/results.json) · [Paired ablation](versus-power.json)
