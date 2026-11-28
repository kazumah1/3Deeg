# Does the EEG swap effect depend on pooling diffusion draws?

On the 144 original EEG-3D objects, correct EEG reduced adjusted-template surface error by **10.43%** relative to same-category swapped EEG when a single noise draw was used (99% category interval **4.66–17.46%**). This averages the errors of all five eligible single draws. Pooling their five surface proposals before scoring gave **10.17%** (4.36–17.39%). We used the same checkpoint, the same target and the same noise in the two EEG conditions.

## Reproduce the comparison

Extract the ZIP into one directory. From that directory, run the command below with Python 3.10+ and NumPy installed. It works offline. The CSV includes both conditions for every object and every draw, plus the pooled condition and unchanged training medoid.

```sh
python replay.py --check
```

For all estimates and intervals, run `python replay.py`. A positive percentage means lower symmetric squared Chamfer error. The reference error is the denominator. Both members of a same-category pair are averaged first, and the intervals resample 72 categories. Five draws per object still yield 72 category units. Replaying the archived scores verifies the arithmetic. The following optional step reconstructs the scores from the original generated clouds and packed meshes.

```sh
python score_clouds.py --packed /path/to/packed \
  --correct /path/to/correct.npz --swapped /path/to/swapped.npz \
  --output regenerated.csv
python replay.py --costs regenerated.csv --check
```

The optional reconstruction also requires SciPy and the historical correct and swapped prediction archives. Each archive contains object indices, target clouds and five 8,192-point predictions per object. The packed folder supplies objects.json and geometry_point_cloud_simple.npy. The CPU scorer chooses the most representative of seven training meshes in each known category and moves each template point halfway toward its nearest generated point. The sampled target mesh first enters when the output is graded or checked for identity. For the pooled surface, it averages the five proposed locations before taking the halfway step.

## What follows from the result?

- On this panel, all five single-draw comparisons favored correct EEG at the group level, ranging from 9.93% to 10.86%. Forty of 72 categories favored correct EEG under every draw.
- Relative to the unchanged representative training mesh, correct EEG improved mean surface error by 10.57% for one draw and 10.05% after pooling. A separately learned category average is a different comparator.
- Pooling changed correct-input error by less than 1%. It slightly reduced the absolute correct-versus-swapped difference. This small shift is specific to the measured checkpoint and five archived draws.
- This holds across generation noise on the historical objects. Object and participant generalization require separate evidence. The historic study used pooled signals from 12 calibrated viewers.

The replay includes no recordings, meshes or weights. The numerical cross-check recovered all 432 archived pooled object scores to floating-point precision and verified 1,440 clouds against the six original batch files. See PROTOCOL.md, verification.json and expected.json.
