"""Reconstruct both terms of the refit EEG surface error using the saved clouds."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "training_shape_directions"))
from decoder import TrainingShapeBasis


def normalized(points):
    centered = np.asarray(points[:, :3], dtype=float) - points[:, :3].astype(float).mean(axis=0)
    return (centered / np.linalg.norm(centered, axis=1).max()).astype(np.float32)


def closest(draw, base):
    return draw[cKDTree(draw).query(base)[1]].astype(float)


def check_arrays(folder, packed, fit_path):
    with (folder / "object-scores.csv").open() as f:
        ledger = {(r["object"], r["sample"]): r for r in csv.DictReader(f)}
    assert len(ledger) == 488
    ids = json.loads((packed / "objects.json").read_text())["objects"]
    raw = np.load(packed / "geometry_point_cloud_simple.npy", mmap_mode="r")
    points_a = np.random.default_rng(0).choice(8192, 2048, replace=False)
    points_b = np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192), points_a), 2048, replace=False)
    bases = {}
    with np.load(fit_path) as fit:
        train = fit["points"][:, points_a]
        names = fit["ids"].tolist()
    for cat in sorted({n.rsplit("_", 1)[0] for n in names}):
        fit_rows = [i for i, n in enumerate(names) if n.rsplit("_", 1)[0] == cat]
        assert len(fit_rows) == 5
        bases[cat] = TrainingShapeBasis.fit(train[fit_rows]).average
    rows, checked, worst = [], set(), 0.0
    forecasts = sorted(folder.glob("pair-*.npz"))
    assert len(forecasts) == 122
    for path in forecasts:
        with np.load(path, allow_pickle=False) as z:
            category, panel, targets = z["category"].item(), z["panel"].item(), z["ids"].tolist()
            eeg = z["clouds"][0]
        base = bases[category]
        proposals = [np.mean([closest(draw, base) for draw in sibling], axis=0) for sibling in eeg]
        edit = (proposals[0] - proposals[1]) / 4
        for j, obj in enumerate(targets):
            cloud = normalized(raw[ids.index(obj)])
            side = 1 if j == 0 else -1
            for s, indices in [("primary", points_a), ("second", points_b)]:
                truth = cloud[indices]
                target_tree = cKDTree(truth)
                expected = ledger[obj, s]
                assert expected["category"] == category and expected["panel"] == panel
                assert (obj, s) not in checked
                checked.add((obj, s))
                row = dict(panel=panel, sample=s, category=category, object=obj)
                for key, surf in [("eeg", base + side * edit), ("eeg_reversed", base - side * edit), ("average", base)]:
                    to_target = np.mean(target_tree.query(surf)[0] ** 2)
                    from_target = np.mean(cKDTree(surf).query(truth)[0] ** 2)
                    err = abs(to_target + from_target - float(expected[key]))
                    if not np.isfinite(err) or err > 1e-8:
                        raise ValueError(f"Surface score mismatch for {obj}/{s}/{key}: {err}")
                    worst = max(err, worst)
                    row[key + "_to_target"] = to_target
                    row[key + "_from_target"] = from_target
                rows.append(row)
    assert checked == set(ledger)
    return rows, worst


def summarize(rows, worst):
    result = {"max_score_difference": worst, "scores_verified": 3 * len(rows)}
    for panel in ["new", "original"]:
        result[panel] = {}
        for sample in ["primary", "second"]:
            cats = defaultdict(list)
            for r in rows:
                if r["panel"] == panel and r["sample"] == sample:
                    cats[r["category"]].append(r)
            assert len(cats) == 61 and all(len(g) == 2 for g in cats.values())
            boot = np.random.default_rng(261128).integers(61, size=(10000, 61))
            entry = {}
            def total(r, key):
                return sum(r[key + term] for term in ["_to_target", "_from_target"])
            entry["objects_beating_both"] = sum(int(total(r, "eeg") < min(total(r, "eeg_reversed"), total(r, "average"))) for group in cats.values() for r in group)
            wins = [sum(total(r, "eeg") < total(r, "eeg_reversed") for r in group) for group in cats.values()]
            entry["swap_wins_per_category"] = dict(sorted(Counter(map(int, wins)).items()))
            for control in ["average", "eeg_reversed"]:
                for term in ["_to_target", "_from_target"]:
                    delta = np.array([np.mean([r[control + term] - r["eeg" + term] for r in cats[c]]) for c in sorted(cats)])
                    entry[control + term] = [delta.mean(), *np.quantile(delta[boot].mean(axis=1), [.005, .995])]
            result[panel][sample] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, worst = check_arrays(args.run, ROOT / "data/neuro-3d/packed", ROOT / "runs/diffusion-replication/fit.npz")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "directional-object-scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "directions.json").write_text(json.dumps(summarize(rows, worst), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
