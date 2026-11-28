"""Fit signed radial actions against symmetric surface distance across held categories."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
root = here.parents[3]
assert hashlib.sha256((here / "PROTOCOL.md").read_bytes()).hexdigest() == (here / "lock.sha256").read_text().split()[0]
sys.path.insert(0, str(root / "benchmark/training_shape_directions"))
from decoder import TrainingShapeBasis

actions = np.array([0, .07, -.07, .14, -.14])
with np.load(root / "runs/diffusion-replication/fit.npz") as data:
    ids, clouds = data["ids"], data["points"]
with np.load(root / "benchmark/height_profiles/movies/measurements.npz") as data:
    names = data["ids"].tolist()
    features = data["features"][[names.index(k) for k in ids]].reshape(len(ids), -1)
archived = pd.read_csv(here.parent / "costs.csv").set_index(["object", "donor"])
order = np.random.default_rng(261142).permutation(8192)
targets = clouds[:, order[3072:5120]]
trees = [cKDTree(t) for t in targets]
cats = np.array([k.rsplit("_", 1)[0] for k in ids])
rows, differences, costs = [], [], []
for category in np.unique(cats):
    members = np.flatnonzero(cats == category)
    for i, j in combinations(members, 2):
        support = np.setdiff1d(members, [i, j])
        base = TrainingShapeBasis.fit(clouds[support][:, order[:1024]]).average
        center = base.astype(float).mean(0)
        vec = base - center
        radius = np.linalg.norm(vec, axis=1)
        ratio = np.where(radius > 0, radius / np.quantile(radius, .9), 1.)
        losses = []
        for action in actions:
            loss = 0.
            for target, sign in [(i, 1), (j, -1)]:
                shape = center + vec * ratio[:, None] ** (sign * action)
                loss += (trees[target].query(shape)[0]**2).mean()
                loss += (cKDTree(shape).query(targets[target])[0]**2).mean()
            losses.append(loss / 2)
        previous = archived.loc[[(ids[i], ids[j]), (ids[j], ids[i])]].mean(numeric_only=True)
        np.testing.assert_allclose(losses[0], previous.unchanged, atol=1e-8, rtol=0)
        rows.append(dict(category=category, first=ids[i], second=ids[j], archived=previous.silhouette))
        costs.append(losses)
        differences.append(features[i] - features[j])

def ridge(x, y, train, intercept):
    origin = x[train].mean(0) if intercept else 0.
    mean = y[train].mean(0) if intercept else 0.
    shifted = x - origin
    scale = np.sqrt((shifted[train]**2).mean(0))
    z = shifted / np.where(scale > 1e-8, scale, 1.)
    design = z[train]
    penalty = (design**2).sum() / len(design)
    return mean + z @ np.linalg.solve(design.T @ design + penalty*np.eye(z.shape[1]), design.T @ (y[train] - mean))

frame = pd.DataFrame(rows)
c = np.asarray(costs)
x = np.asarray(differences, dtype=float)
index = np.arange(len(x))
groups = np.unique(cats)
assert len(groups) == 61 and frame.groupby("category").size().eq(10).all()
for fold in range(5):
    test = frame.category.isin(groups[fold::5]).to_numpy()
    train = ~test
    plus, minus = c[:, [1, 3]], c[:, [2, 4]]
    odd = ridge(x, (plus-minus)/2, train, False)
    even = ridge(abs(x), (plus+minus)/2-c[:, :1], train, True)
    pred = np.column_stack([np.zeros(len(x)), even[:,0]+odd[:,0], even[:,0]-odd[:,0],
                            even[:,1]+odd[:,1], even[:,1]-odd[:,1]])
    choice = pred.argmin(1)
    signed = np.column_stack([np.zeros(len(x), dtype=int), 1+(odd[:,0]>0), 3+(odd[:,1]>0)])
    by_size = c[index[:,None], signed]
    common = by_size[train].mean(0).argmin()
    frame.loc[test, "common"] = by_size[test, common]
    frame.loc[test, "chosen"] = c[index[test], choice[test]]
    frame.loc[test, "action"] = actions[choice[test]]
    for category in groups[fold::5]:
        subset = (frame.category == category).to_numpy()
        counts = np.bincount((choice[subset]+1)//2, minlength=3)
        frame.loc[subset, "reassigned"] = by_size[subset] @ (counts / counts.sum())

frame["unchanged"] = c[:,0]
frame["oracle"] = c.min(1)
assert frame.notna().all().all()
frame.to_csv(here/"pairs.csv", index=False)
table = frame.groupby("category").mean(numeric_only=True)
draw = np.random.default_rng(291562).integers(61,size=(10000,61))
out = {}
for method, ref in [("chosen", k) for k in ["common","reassigned","archived","unchanged"]] + [("oracle","unchanged")]:
    a, b = table[method].to_numpy(), table[ref].to_numpy()
    out[method+"_vs_"+ref] = [100*(1-a.mean()/b.mean()), *np.quantile(100*(1-a[draw].mean(1)/b[draw].mean(1)), [.005,.995])]
(here/"results.json").write_text(json.dumps(out, indent=2)+"\n")
print(out, frame.action.abs().value_counts().to_dict())
