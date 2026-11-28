"""Can a held-out movie select the primitive family gate for a known category?"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import OPTIONS, FIT_HASH, axes_of, fit_part, directions
import hashlib

ROOT = HERE.parents[2]


def candidate_losses(points):
    unique = np.unique(points, axis=0)
    ix = np.random.default_rng(261127).permutation(len(unique))[:4096]
    fit, select, grade = np.split(unique[ix].astype(float), [2048, 3072])
    order = np.argsort(fit @ axes_of(fit)[:, 0], kind="stable")
    parts = [fit_part(fit[rows], 261130 + 2 * i) for i, rows in enumerate(np.split(order, 2))]
    def score(targets, sample):
        tree = cKDTree(targets)
        return np.array([directions(np.concatenate([parts[i][fam][sample] for i, fam in enumerate(option)]),
                                    targets, tree).sum() for option in OPTIONS])
    selection = score(select, 0)
    grading = score(grade, 1)
    return grading[[np.argmin(selection[:2]), 2 + np.argmin(selection[2:]), np.argmin(selection)]]


def run():
    payload = ROOT / "runs/diffusion-replication/fit.npz"
    with payload.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == FIT_HASH
    with np.load(payload) as fit:
        names, movies = fit["ids"].astype(str), fit["video"].astype(float)
        costs = np.array([candidate_losses(x) for x in fit["points"]])
    with (HERE.parent / "object-costs.csv").open() as stream:
        prior = {r["object"]: r for r in csv.DictReader(stream)}
    for obj, (hom, _, oracle) in zip(names, costs, strict=True):
        for field, actual in [("homogeneous", hom), ("expanded", oracle)]:
            target = sum(float(prior[obj][field + suffix]) for suffix in ["_prediction_to_target", "_target_to_prediction"])
            assert abs(target - actual) <= 1e-10
    cats = np.array([n.rsplit("_", 1)[0] for n in names])
    rng = np.random.default_rng(261133)
    indices = np.array([rng.permutation(sorted(np.where(cats == c)[0], key=lambda j: names[j])) for c in sorted(set(cats))])
    assert indices.shape == (61, 5)
    observed = costs[:, 0] - costs[:, 1]
    rows = []
    for fold, pair in enumerate(itertools.combinations(range(5), 2)):
        train = indices[:, [p for p in range(5) if p not in pair]]
        test = indices[:, list(pair)]
        assert not np.intersect1d(train, test).size
        x_mean = movies[train].mean(axis=1, keepdims=True)
        y_mean = observed[train].mean(axis=1, keepdims=True)
        x = (movies[train] - x_mean).reshape(183, -1)
        y = (observed[train] - y_mean).ravel()
        gram = x @ x.T
        alpha = np.trace(gram) / len(x)
        assert alpha > 0
        coefficients = x.T @ np.linalg.solve(gram + alpha * np.eye(len(x)), y)
        predicted = y_mean + (movies[test] - x_mean) @ coefficients
        for ci, twins in enumerate(test):
            for side, obj in enumerate(twins):
                row = dict(fold=fold, object=names[obj], donor=names[twins[1-side]], category=cats[obj])
                for label, signal in [("movie", predicted[ci, side]), ("swapped", predicted[ci, 1-side]),
                                      ("category_only", y_mean[ci, 0])]:
                    row[label] = costs[obj, int(signal > 0)]
                    row[label + "_mixed"] = int(signal > 0)
                row.update(homogeneous=costs[obj, 0], forced_mixed=costs[obj, 1], oracle=costs[obj, 2])
                rows.append(row)
    with (HERE / "fold-costs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert len(rows) == 1220 and all(sum(r["object"] == n for r in rows) == 4 for n in names)
    keys = ["movie", "swapped", "category_only", "homogeneous", "forced_mixed", "oracle"]
    category_costs = np.array([[np.mean([r[k] for r in rows if r["category"] == c]) for k in keys] for c in sorted(set(cats))])
    boot = np.random.default_rng(261134).integers(61, size=(10000, 61))
    out = dict(objects=305, unique_categories=61, folds=10, comparisons={}, mean_costs=dict(zip(keys, category_costs.mean(0))))
    for k, control in enumerate(keys[1:], 1):
        estimates = 100 * (1 - category_costs[:, 0][boot].mean(1) / category_costs[:, k][boot].mean(1))
        out["comparisons"][control] = [100 * (1 - category_costs[:, 0].mean() / category_costs[:, k].mean()),
                                       *np.quantile(estimates, [.005, .995])]
    out["movie_gate_passed"] = all(out["comparisons"][k][1] > 0 for k in ["swapped", "category_only"])
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
