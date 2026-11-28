"""Recompute the registered paired diffusion comparisons from object costs on CPU."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRASTS = [
    ("eeg", "eeg_reversed"), ("eeg", "average"), ("eeg", "timing"),
    ("movie", "average"), ("movie", "movie_reversed"), ("timing", "average"),
    ("ordinary_medoid_eeg", "ordinary_medoid_swapped"), ("ordinary_medoid_eeg", "medoid"),
]


def replay(path):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    categories = sorted({r["category"] for r in rows})
    assert len(categories) == 61 and len(rows) == 488
    grouped = {}
    for r in rows:
        group = grouped.setdefault((r["panel"], r["sample"], r["category"]), {})
        assert r["object"] not in group
        group[r["object"]] = r
    assert len(grouped) == 244 and all(len(pair) == 2 for pair in grouped.values())
    boot = np.random.default_rng(261128).integers(61, size=(10000, 61))
    output = {}
    deltas = {}
    panels = {}
    for panel in ("original", "new"):
        panels[panel] = set()
        for sample in ("primary", "second"):
            by_category = [grouped[panel, sample, c] for c in categories]
            identities = {name for g in by_category for name in g}
            assert len(identities) == 122
            if sample == "second":
                assert identities == panels[panel]
            panels[panel] = identities
            stats = {}
            for method, reference in CONTRASTS:
                def means(field):
                    return np.array([sum(float(row[field]) for row in g.values()) / 2 for g in by_category])
                model, ref = means(method), means(reference)
                assert np.isfinite(model).all() and np.isfinite(ref).all() and (ref > 0).all()
                differences = ref - model
                values = 100 * differences[boot].sum(axis=1) / ref[boot].sum(axis=1)
                stats[method + "_over_" + reference] = [
                    100 * differences.sum() / ref.sum(), *np.quantile(values, [.005, .995])]
                if reference == "eeg_reversed":
                    deltas[panel, sample] = differences
            output.setdefault(panel, {})[sample] = stats
    assert panels["new"].isdisjoint(panels["original"])
    output["original_minus_second_absolute_swap_benefit"] = {}
    for sample in ("primary", "second"):
        differences = deltas["original", sample] - deltas["new", sample]
        output["original_minus_second_absolute_swap_benefit"][sample] = [
            differences.mean(), *np.quantile(differences[boot].mean(axis=1), [.005, .995])]
    primary = output["new"]["primary"]
    secondary = output["new"]["second"]
    main = ["eeg_over_eeg_reversed", "eeg_over_average"]
    output["decision"] = {
        "replication": all(primary[k][1] > 0 and secondary[k][0] > 0 for k in main),
        "beyond_schedule_primary": bool(primary["eeg_over_timing"][1] > 0),
        "visual_path_primary": all(primary[k][1] > 0 for k in ["movie_over_average", "movie_over_movie_reversed"]),
    }
    return output


def check(calculated, expected):
    if isinstance(calculated, dict):
        assert calculated.keys() == expected.keys()
        for key in calculated:
            check(calculated[key], expected[key])
    elif isinstance(calculated, bool):
        assert calculated is expected
    else:
        np.testing.assert_allclose(calculated, expected, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", type=Path, default=HERE / "object-scores.csv")
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    output = replay(args.costs)
    if args.check:
        check(output, json.loads(args.check.read_text()))
        print("All panel estimates, category intervals and primary decisions agree.")
    else:
        print(json.dumps(output, indent=2, allow_nan=False))
