"""Score same-category swaps using native and standardized point-cloud surfaces."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SIGNS = np.array(list(product((-1, 1), repeat=3)))
DIRECTIONS = np.array([v for v in product((-1, 0, 1), repeat=3)
                       if next((i for i in v if i), 0) == 1], dtype=float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)
GROUP = ["category", "pair", "viewer", "observation", "seed"]


def standardize(fit, evaluation):
    center = fit.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(fit.T))
    if values[0] <= values[-1] * 1e-10:
        raise ValueError("Standardized scores require a full-rank 3D point cloud.")
    transform = vectors[:, ::-1] / np.sqrt(values[::-1])
    return (fit - center) @ transform, (evaluation - center) @ transform


def projected_quantiles(points):
    return np.quantile(points @ DIRECTIONS.T, np.arange(1, 20) / 20, axis=0)


def chamfer(a, b):
    forward = cKDTree(b).query(a)[0]
    backward = cKDTree(a).query(b)[0]
    return np.mean(forward ** 2) + np.mean(backward ** 2)


def prepare_target(halves):
    native = np.concatenate(halves)
    passes = []
    for fit, scoring in (halves, halves[::-1]):
        aligned, held = standardize(fit, scoring)
        passes.append((projected_quantiles(aligned), held))
    return native, passes


def prepare_prediction(points):
    standardized, _ = standardize(points, points)
    quantiles = np.stack([projected_quantiles(standardized * sign) for sign in SIGNS])
    return points, standardized, quantiles


def errors(prediction, target):
    points, standardized, quantiles = prediction
    native, passes = target
    losses = []
    for target_quantiles, held in passes:
        alignment = np.mean((quantiles - target_quantiles) ** 2, axis=(1, 2))
        losses.append(chamfer(standardized * SIGNS[alignment.argmin()], held))
    return chamfer(points, native), np.mean(losses)


def validate(manifest, objects, targets, predictions, baseline, swapped_inputs=None, donor_ids=None):
    required = [*GROUP, "object", "row"]
    if not set(required).issubset(manifest) or manifest[required].isna().any().any():
        raise ValueError("Manifest requires complete group, object and row fields.")
    if len(manifest) == 0 or not np.array_equal(np.sort(manifest.row), np.arange(len(manifest))):
        raise ValueError("row must index each prediction exactly once.")
    if len(set(objects)) != len(objects) or set(manifest.object) != set(objects):
        raise ValueError("object_ids must uniquely cover the manifest objects.")
    if targets.ndim != 4 or targets.shape[:2] != (len(objects), 2):
        raise ValueError("targets must have shape (objects, 2, points, 3).")
    surfaces = [x for x in (predictions, baseline, swapped_inputs) if x is not None]
    for values in surfaces:
        if values.ndim != 3 or len(values) != len(manifest):
            raise ValueError("Each predicted or baseline surface array must have shape (rows, points, 3).")
    for values in [targets, *surfaces]:
        if values.shape[-1] != 3 or values.shape[-2] < 4 or not np.isfinite(values).all():
            raise ValueError("Expected finite XYZ arrays with at least four points.")
    sizes = manifest.groupby(GROUP).size()
    members = manifest[["category", "pair", "object"]].drop_duplicates()
    if not sizes.eq(2).all() or manifest.duplicated(GROUP + ["object"]).any():
        raise ValueError("Every swap group must contain exactly two distinct objects.")
    if not members.groupby(["category", "pair"]).size().eq(2).all() or members.object.duplicated().any():
        raise ValueError("Each object must have one category and one fixed partner.")
    if (swapped_inputs is None) != (donor_ids is None):
        raise ValueError("Supply swapped_inputs and donor_ids together for a decoder-input swap.")
    if donor_ids is not None:
        partners = members.merge(members, on=["category", "pair"], suffixes=("", "_partner"))
        peers = partners[partners.object != partners.object_partner].set_index("object").object_partner
        expected = manifest.sort_values("row").object.map(peers).to_numpy()
        if not np.array_equal(donor_ids, expected):
            raise ValueError("Each donor ID must match the target's paired object in prediction row order.")


def score(manifest, objects, targets, predictions, baseline=None, swapped_inputs=None, donor_ids=None):
    validate(manifest, objects, targets, predictions, baseline, swapped_inputs, donor_ids)
    prepared = {key: prepare_target(x) for key, x in zip(objects, targets)}
    rows = []
    for group, pair in manifest.groupby(GROUP, sort=True):
        a, b = pair.sort_values("object").itertuples(index=False)
        for own, rival in ((a, b), (b, a)):
            pred = prepare_prediction(predictions[own.row])
            for kind, target in [("own", own), ("swapped", rival)]:
                native, residual = errors(pred, prepared[target.object])
                rows.append([*group, target.object, own.object, kind, native, residual])
            if swapped_inputs is not None:
                rerun = prepare_prediction(swapped_inputs[own.row])
                native, residual = errors(rerun, prepared[own.object])
                rows.append([*group, own.object, rival.object, "swapped_input", native, residual])
            if baseline is not None:
                native, residual = errors(prepare_prediction(baseline[own.row]), prepared[own.object])
                rows.append([*group, own.object, own.object, "baseline", native, residual])
    return pd.DataFrame(rows, columns=[*GROUP, "target", "source", "condition", "native", "standardized"])


def category_means(series):
    # Give each pair, viewer and category equal weight at its own level.
    return (series.groupby(["category", "viewer", "pair"]).mean()
            .groupby(["category", "viewer"]).mean().groupby("category").mean())


def summarize(scores, confidence=.975, bootstrap_seed=202611317):
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie between zero and one.")
    results = []
    for metric in ["native", "standardized"]:
        wide = scores.pivot(index=GROUP + ["target"], columns="condition", values=metric)
        difference = wide.swapped - wide.own
        assignment = difference.groupby(GROUP).sum()
        assignment_rate = category_means((assignment > 0) + .5 * (assignment == 0)).mean()
        for ref in wide.columns.drop("own"):
            diff = category_means(wide[ref] - wide.own)
            reference_error = category_means(wide[ref]).mean()
            tail = (1 - confidence) / 2
            rng = np.random.default_rng(bootstrap_seed)
            samples = rng.choice(diff.to_numpy(), (20000, len(diff))).mean(axis=1)
            lo, hi = np.quantile(samples, [tail, 1-tail]) if len(diff) > 1 else (np.nan, np.nan)
            results.append([metric, ref, len(diff), diff.mean(), reference_error,
                            100 * diff.mean()/reference_error if reference_error > 0 else np.nan,
                            lo, hi, assignment_rate if ref == "swapped" else np.nan])
    return pd.DataFrame(results, columns=["metric", "reference", "categories", "gain",
                        "reference_error", "percent", "lower", "upper", "assignment"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("clouds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--confidence", type=float, default=.975)
    parser.add_argument("--bootstrap-seed", type=int, default=202611317)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest, dtype={**{k: str for k in GROUP + ["object"]}, "row": int},
                           keep_default_na=False)
    if manifest[GROUP + ["object"]].eq("").any().any():
        parser.error("Empty identifiers in the manifest.")
    with np.load(args.clouds, allow_pickle=False) as data:
        results = score(manifest, data["object_ids"].astype(str), data["targets"].astype(float),
                        data["predictions"].astype(float), data["baseline"].astype(float) if "baseline" in data else None,
                        data["swapped_inputs"].astype(float) if "swapped_inputs" in data else None,
                        data["donor_ids"].astype(str) if "donor_ids" in data else None)
    summary = summarize(results, args.confidence, args.bootstrap_seed)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "query-errors.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
