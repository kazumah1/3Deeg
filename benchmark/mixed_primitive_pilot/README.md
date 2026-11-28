# Two geometry primitives on 305 development objects

Giving each of two fitted parts its own choice of box or ellipsoid reduced mean surface error by **0.92%** (99% category-bootstrap interval **0.41% to 1.51%**) compared with choosing either two boxes or two ellipsoids for the object. The simpler baseline already picked the better family from a separate set of target points. The expanded model chose mixed parts for **128 of 305** objects. All 61 development categories contributed five objects.

| Disjoint grading points | Best same-family option selected on separate points | Expanded choice | Relative reduction (99% interval) |
|---|---:|---:|---:|
| Symmetric squared Chamfer | 0.019516 | 0.019336 | 0.92% (0.41 to 1.51) |
| Predicted surface to true surface | 0.012520 | 0.012470 | 0.40% (−1.07 to 1.92) |
| True surface to predicted surface | 0.006997 | 0.006866 | 1.86% (−0.25 to 3.92) |

The model had access to the real mesh to fit its parts. This gives evidence of a small incremental benefit in the tested two-part representation. Predicting those choices and dimensions from EEG remains an open question. Both directional intervals cross zero, so there is little basis for attributing the gain to better coverage of thin parts specifically. The median split, internal surfaces and equal per-part point counts limit extrapolation to larger mixtures, superquadrics or medial-sphere models.

From the project root, run the command below with Python 3.11+, NumPy and SciPy. It uses the same hash-checked development payload as the diffusion experiment. Choose a new output directory to retain both results.

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python benchmark/mixed_primitive_pilot/run.py --fit runs/diffusion-replication/fit.npz --output runs/mixed-primitives-replay
```

The fit uses three non-overlapping sets of distinct coordinates for fitting, candidate selection and grading. Both models get two primitives with the same continuous parameterization, fitting grid, surface sample budget and grading draw. Their discrete family choices differ. A separate calculation recovered the aggregate from the per-object CSV to within 0.000001 percentage points. [Frozen protocol](PROTOCOL.md) · [Raw object scores](object-costs.csv) · [Numerical results](results.json)

A [follow-up with held-out stimulus movies](movie_gate/README.md) tested whether a simple visual readout could recover the family-choice benefit. It missed both controls.
