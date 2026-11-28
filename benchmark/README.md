# Benchmark assets

[Explore the paired EEG swap result offline](height_profiles/movies/gallery/walkthrough.html). Choose an object pair and a control to see how the two surface losses contribute to the full-panel result. The HTML file can be shared on its own.

[Replay the symposium results](symposium_claims/README.md) from real category-level scores. The portable package checks 28 reported comparisons across eight claims on CPU.

This directory contains primitive-fitting benchmarks and a CPU benchmark for object-specific decoder predictions. It contains derived benchmark artifacts only; the downloaded Neuro-3D source data remains under `data/neuro-3d/`.

| Path | Contents |
| --- | --- |
| [Training-shape directions](training_shape_directions/README.md) | Decode a category-conditioned shape from a few coefficients and replay the historical EEG comparison. |
| [Within-category surface evaluation](within_category_surface/README.md) | Compare correct, swapped and reference surfaces in native and standardized coordinates. |
| `primitive_10_objects.csv` | Fixed held-out ten-object manifest. |
| `primitive_10_objects.npz` | The corresponding XYZ and RGB point clouds. |
| `scripts/prepare_primitive_benchmark.py` | Rebuilds the fixed subset. |
| `scripts/benchmark_oriented_cuboids.py` | Fits and scores oriented-cuboid baselines. |
| `oriented_cuboid/ten_object/` | Ten-object cuboid parameters, scores, and run summary used by the explorer. |
| `oriented_cuboid/training/` | Full training-set cuboid results and preview. |
| `oriented_cuboid_fitting.md` | Conceptual and implementation guide. |
| `scripts/benchmark_k_oriented_cuboids.py` | Fits and scores the hardcoded k=4 cuboid baseline. |
| `k_oriented_cuboid/k4_ten_object/` | Precomputed k=4 parameters, scores, and summary for the explorer. |
| `k_oriented_cuboid_fitting.md` | k=4 method and run guide. |

Run the prepared ten-object cuboid benchmark with:

```sh
.venv/bin/python benchmark/scripts/benchmark_oriented_cuboids.py \
  --manifest benchmark/primitive_10_objects.csv
```

Run the k=4 comparison with:

```sh
.venv/bin/python benchmark/scripts/benchmark_k_oriented_cuboids.py \
  --manifest benchmark/primitive_10_objects.csv
```

[Historical EEG diffusion swap](diffusion_swap/README.md) compares one generation draw with five pooled draws using 144 objects. A teammate can reproduce the surface-error reductions and uncertainty offline from the bundled scores.

[EEG research checkpoint and learning packet](../docs/eeg-followup/README.md) collects the locked object-disjoint diffusion test, the historical object-level audit and the two-family geometry pilot.

[Locked diffusion replication](diffusion_replication/README.md) includes both object panels, numerical replay, geometric sensitivity and the direct movie-versus-outline diagnostic.
