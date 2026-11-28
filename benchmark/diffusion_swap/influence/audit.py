"""Descriptive influence audit of the historical pooled shape predictions."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize():
    with (HERE.parent / "object_costs.csv").open() as source:
        rows = [row for row in csv.DictReader(source) if row["draw"] == "pooled"]
    categories = sorted({row["category"] for row in rows})
    assert len(categories) == 72 and len({row["object"] for row in rows}) == len(rows) == 144
    ordered = sorted(rows, key=lambda r: (r["category"], r["object"]))
    for a, b in zip(ordered[::2], ordered[1::2], strict=True):
        assert a["category"] == b["category"] and (a["donor"], b["donor"]) == (b["object"], a["object"])
    def costs(key):
        return np.array([float(r[key]) for r in ordered]).reshape(-1, 2)
    correct = costs("correct")
    result = {"objects_beating_both_controls": int(((correct < costs("swapped")) & (correct < costs("medoid"))).sum())}
    for key in ["swapped", "medoid"]:
        reference = costs(key)
        delta = reference - correct
        benefit = delta.mean(axis=1)
        default = reference.mean(axis=1)
        def reduction(indices):
            return float(100 * benefit[indices].sum() / default[indices].sum())
        ids = np.arange(len(categories))
        top = np.argsort(-benefit, kind="stable")[:7]
        leave_one = [reduction(ids != i) for i in ids]
        result[key] = {
            "relative_reduction_pct": reduction(ids),
            "target_win_counts_per_category": dict(sorted(Counter(map(int, (delta > 0).sum(axis=1))).items())),
            "target_ties": int((delta == 0).sum()),
            "categories_positive_on_average": int((benefit > 0).sum()),
            "drop_one_range_pct": [min(leave_one), max(leave_one)],
            "drop_seven_reduction_pct": reduction(~np.isin(ids, top)),
            "seven_share_of_positive_benefit_pct": float(100 * benefit[top].clip(min=0).sum() / benefit.clip(min=0).sum()),
            "seven_categories": [categories[i] for i in top],
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
