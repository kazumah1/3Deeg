"""Make a small synthetic fixture with a real shape difference in each pair."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
import pandas as pd


def draw(rng, shape, size):
    x = rng.normal(size=(size, 3)) * [1.5, .8, .4]
    if shape == 1:
        x[:, 1] += .75 * (x[:, 0] ** 2 - 2.25)
    return x


def main(path):
    rng = np.random.default_rng(24)
    ids, halves, predictions, baseline, manifest = [], [], [], [], []
    swapped_inputs, donors = [], []
    for cat in ("A", "B", "C"):
        for shape in (0, 1):
            name = f"{cat}_{shape}"
            ids.append(name)
            halves.append([draw(rng, shape, 256), draw(rng, shape, 256)])
            swapped_inputs.append(draw(deepcopy(rng), 1 - shape, 256))
            donors.append(f"{cat}_{1-shape}")
            predictions.append(draw(rng, shape, 256))
            baseline.append(draw(rng, 0, 256))
            manifest.append([cat, "pair1", "demo", "1", "1", name, len(manifest)])
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path/"clouds.npz", object_ids=ids, targets=halves,
                        predictions=predictions, baseline=baseline,
                        swapped_inputs=swapped_inputs, donor_ids=donors)
    pd.DataFrame(manifest, columns=["category", "pair", "viewer", "observation", "seed",
                                   "object", "row"]).to_csv(path/"manifest.csv", index=False)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
