"""Evaluate two-family primitive capacity using only the locked development meshes."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
FIT_HASH = "9d02306eddf5e8592267d97bb24246a38d54d4824f591a2954ce05b7bb6bd3b1"
FAMILIES = ("box", "ellipsoid")
OPTIONS = [(0, 0), (1, 1), (0, 1), (1, 0)]


def axes_of(points):
    return np.linalg.eigh(np.cov(points.T))[1][:, ::-1]


def surface(family, radii, seed, count=512):
    rng = np.random.default_rng(seed)
    if family == "box":
        weights = 1.0 / radii
        normal = rng.choice(3, count, p=weights / weights.sum())
        points = rng.uniform(-1, 1, (count, 3))
        points[np.arange(count), normal] = rng.choice([-1, 1], count)
        return points * radii
    batches = []
    remaining = count
    while remaining:
        proposal = rng.normal(size=(2 * remaining + 64, 3))
        proposal /= np.linalg.norm(proposal, axis=1, keepdims=True)
        acceptance = np.linalg.norm(proposal * (radii.min() / radii), axis=1)
        selected = proposal[rng.random(len(proposal)) < acceptance][:remaining]
        batches.append(selected)
        remaining -= len(selected)
    return np.vstack(batches) * radii


def directions(pred, target, target_tree):
    return np.array([(target_tree.query(pred)[0] ** 2).mean(),
                     (cKDTree(pred).query(target)[0] ** 2).mean()])


def fit_part(points, seed):
    axes = axes_of(points)
    bounds = np.quantile(points @ axes, [.02, .98], axis=0)
    radii = np.maximum((bounds[1] - bounds[0]) / 2, 1e-4)
    center = bounds.mean(axis=0) @ axes.T
    parts = []
    tree = cKDTree(points)
    for family in FAMILIES:
        unit = surface(family, radii, seed) @ axes.T
        scale = min((.8, 1., 1.2), key=lambda s: directions(center + s * unit, points, tree).sum())
        parts.append((center + scale * unit, center + scale * (surface(family, radii, seed + 1) @ axes.T)))
    return parts


def compare(points):
    unique = np.unique(points, axis=0)
    if len(unique) < 4096:
        return None
    ix = np.random.default_rng(261127).permutation(len(unique))[:4096]
    fit, select, grade = np.split(unique[ix].astype(float), [2048, 3072])
    order = np.argsort(fit @ axes_of(fit)[:, 0], kind="stable")
    parts = [fit_part(fit[rows], 261130 + 2 * i) for i, rows in enumerate(np.split(order, 2))]
    def render(option, sample):
        return np.concatenate([parts[i][fam][sample] for i, fam in enumerate(option)])
    selector_tree = cKDTree(select)
    scores = [directions(render(o, 0), select, selector_tree).sum() for o in OPTIONS]
    tree = cKDTree(grade)
    result = {}
    for label, best in [("homogeneous", int(np.argmin(scores[:2]))), ("expanded", int(np.argmin(scores)))]:
        p, t = directions(render(OPTIONS[best], 1), grade, tree)
        result.update({label: "+".join(FAMILIES[i] for i in OPTIONS[best]),
                       label + "_prediction_to_target": p, label + "_target_to_prediction": t})
    return result


def summarize(rows):
    categories = sorted({r["category"] for r in rows})
    indices = np.random.default_rng(261129).integers(len(categories), size=(10000, len(categories)))
    result = {}
    for term in ["total", "prediction_to_target", "target_to_prediction"]:
        def per_category(label):
            def loss(row):
                if term == "total":
                    return row[label + "_prediction_to_target"] + row[label + "_target_to_prediction"]
                return row[label + "_" + term]
            return np.array([np.mean([loss(r) for r in rows if r["category"] == c]) for c in categories])
        ref, expanded = (per_category(label) for label in ["homogeneous", "expanded"])
        boot = 100 * (1 - expanded[indices].mean(1) / ref[indices].mean(1))
        result[term] = dict(homogeneous=float(ref.mean()), expanded=float(expanded.mean()),
                            reduction_pct=float(100 * (1 - expanded.mean() / ref.mean())),
                            interval_99=np.quantile(boot, [.005, .995]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.fit.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == FIT_HASH
    rows, skipped = [], []
    with np.load(args.fit, allow_pickle=False) as data:
        assert len(set(data["ids"])) == 305
        # Read the compressed payload once outside the loop.
        for label, points in zip(data["ids"].astype(str), data["points"], strict=True):
            result = compare(points)
            if result is None:
                skipped.append(str(label))
            else:
                rows.append(dict(object=label, category=label.rsplit("_", 1)[0], **result))
    assert len(rows) + len(skipped) == 305
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "object-costs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    frequency = {"+".join(pair): sum(r["expanded"] == "+".join(pair) for r in rows)
                 for pair in itertools.product(FAMILIES, repeat=2)}
    report = dict(objects=len(rows), categories=len({r["category"] for r in rows}), skipped=skipped,
                  chosen=frequency, estimates=summarize(rows))
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
