"""Grade the locked two-size movie editor using existing per-object surface costs."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[3]
assert hashlib.sha256((here / "PROTOCOL.md").read_bytes()).hexdigest() == (here / "lock.sha256").read_text().split()[0]
sys.path.insert(0, str(root / "benchmark/height_profiles/direct_eeg"))
from test_width import forecast, gram, slopes

with np.load(root / "runs/diffusion-replication/fit.npz") as data:
    ids, clouds, movies = data["ids"], data["points"].astype(float), data["video"]
with np.load(root / "benchmark/height_profiles/movies/measurements.npz") as data:
    keys = data["ids"].tolist()
    outlines = data["features"][[keys.index(key) for key in ids]].reshape(len(ids), -1)

categories = np.array([key.rsplit("_", 1)[0] for key in ids])
groups = np.unique(categories)
radii = np.linalg.norm(clouds - clouds.mean(axis=1, keepdims=True), axis=2)
median, outer = np.quantile(radii, [.5, .9], axis=1)
target = np.log(median / outer)
centered = target.copy()
for group in groups:
    centered[categories == group] -= target[categories == group].mean()
kernel = gram(movies, categories)
pred = pd.DataFrame(index=ids, columns=["embedding", "outline"], dtype=float)
for fold in range(5):
    test = np.isin(categories, groups[fold::5])
    train = ~test
    pred.loc[ids[test], "embedding"] = forecast([kernel], train, centered)[test]
    pred.loc[ids[test], "outline"] = (outlines[test] @ slopes(outlines[train], target[train, None], categories[train])).ravel()
assert np.isfinite(pred).all().all()
costs = pd.read_csv(here.parent / "costs.csv")
assert len(groups) == 61 and len(ids) == 305 and not costs.duplicated(["object", "donor"]).any()
assert costs.groupby("category").size().eq(20).all() and len(costs) == 1220
diff = pred.loc[costs.object].to_numpy() - pred.loc[costs.donor].to_numpy()
costs["edit"] = diff[:, 0] * diff[:, 1] > 0
costs["selected"] = np.where(costs.edit, costs.silhouette, costs.unchanged)
rate = costs.groupby("category").edit.transform("mean")
costs["random"] = rate * costs.silhouette + (1 - rate) * costs.unchanged
table = costs.groupby("category").mean(numeric_only=True)
draws = np.random.default_rng(291561).integers(len(groups), size=(10000, len(groups)))
result = {"pairs_edited": int(costs.edit.sum()) // 2, "total_pairs": len(costs) // 2}
for ref in ["silhouette", "random", "unchanged"]:
    a, b = table.selected.to_numpy(), table[ref].to_numpy()
    ci = np.quantile(100 * (1 - a[draws].mean(1) / b[draws].mean(1)), [.005, .995])
    result[ref] = [100 * (1 - a.mean() / b.mean()), *ci]
(here / "results.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
