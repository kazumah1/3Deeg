"""Describe category breadth from the two frozen one-target ledgers."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
benchmark = next(p for p in here.parents if p.name == "benchmark")
assert hashlib.sha256((here / "PROTOCOL.md").read_bytes()).hexdigest() == (here / "lock.sha256").read_text().split()[0]
panels = {
    "represented": (here.parent, "own", 61),
    "omitted": (benchmark / "held_category_gallery/surface/four_blend", "eeg", 10),
}
summary = {}
tables = []
for panel, (folder, matched, count) in panels.items():
    frame = pd.read_csv(folder / "costs.csv")
    expected = json.loads((folder / "results.json").read_text())
    assert not frame.duplicated(["object", "sample"]).any()
    for sample, part in frame.groupby("sample"):
        assert part.groupby("category").size().eq(4).all()
        table = part.groupby("category")[[matched, "peer", "unchanged"]].mean().rename(columns={matched: "matched"})
        assert len(table) == count and np.isfinite(table).all().all() and (table > 0).all().all()
        tables.append(table.assign(panel=panel, sample=sample))
        outcome = {"categories": count, "wins_against_both": int((table.matched < table[["peer","unchanged"]].min(axis=1)).sum())}
        for ref in ["peer", "unchanged"]:
            delta = table[ref] - table.matched
            share = 100 * delta / table[ref]
            loo = 100 * (delta.sum() - delta) / (table[ref].sum() - table[ref])
            keep = delta.sort_values(ascending=False).index[3:]
            full = 100 * delta.sum() / table[ref].sum()
            key = ref if panel == "represented" else "eeg_vs_" + ref
            np.testing.assert_allclose(full, expected[sample][key][0], atol=1e-9, rtol=0)
            outcome[ref] = dict(wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                                median_pct=share.median(), full_pct=full,
                                loo_range=[loo.min(), loo.max()],
                                without_top_three_pct=100 * delta[keep].sum() / table.loc[keep,ref].sum())
        summary[panel + "_" + sample] = outcome
pd.concat(tables).to_csv(here / "categories.csv")
(here / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=1))
