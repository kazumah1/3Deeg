"""Recompute the two four-movie summaries from object-level losses."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GALLERY = HERE.parents[1] / "benchmark"
PANELS = {
    "represented": (GALLERY / "height_profiles/movies/gallery/joint_four/blend/one_target", 61, 291550),
    "omitted": (GALLERY / "held_category_gallery/surface/four_blend", 10, 291551),
}


def replay(label, folder, count, seed):
    expected = json.loads((folder / "results.json").read_text())
    with (folder / "costs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["sample"] for r in rows} == set(expected) == {"primary", "second"}
    draws = np.random.default_rng(seed).integers(count, size=(10000, count))
    rosters = []
    for sample, contrasts in expected.items():
        by_category = defaultdict(list)
        for row in rows:
            if row["sample"] == sample:
                by_category[row["category"]].append(row)
        assert len(by_category) == count and all(len(g) == 4 for g in by_category.values())
        roster = {(r["category"], r["object"]) for g in by_category.values() for r in g}
        assert len({obj for _, obj in roster}) == 4 * count
        rosters.append(roster)
        for key, archived in contrasts.items():
            own, ref = ("own", key) if label == "represented" else key.split("_vs_")
            means = np.array([[np.mean([float(r[k]) for r in by_category[c]])
                               for k in (own, ref)] for c in sorted(by_category)])
            assert (means > 0).all() and np.isfinite(means).all()
            actual = means.mean(axis=0)
            bootstrap = means[draws].mean(axis=1)
            gain = 100 * (1 - actual[0] / actual[1])
            lower, upper = np.quantile(100 * (1 - bootstrap[:, 0] / bootstrap[:, 1]), [.005, .995])
            np.testing.assert_allclose([gain, lower, upper], archived, rtol=0, atol=1e-9)
            if ref == "peer":
                print(f"{label}, {sample}, {4 * count} objects: {gain:.2f}% [{lower:.2f}, {upper:.2f}]")
    assert rosters[0] == rosters[1]
    return {category for category, _ in rosters[0]}


if __name__ == "__main__":
    represented, omitted = [replay(name, *args) for name, args in PANELS.items()]
    assert represented.isdisjoint(omitted)
    print("All archived contrasts and intervals reproduced.")
