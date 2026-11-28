"""Inventory target repetition and gallery coverage without reading performance outcomes."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = next(p.parent for p in here.parents if p.name == "benchmark")
runs = root / "runs"
rows = pd.read_csv(runs / "repeat-gallery/source-hashes.csv.gz")
with np.load(runs / "diffusion-replication/query.npz") as data:
    roster = pd.DataFrame({name: data[key] for name,key in
                           [("object","ids"),("category","categories"),("panel","panels")]})
with np.load(runs / "eeg-viewer-dependence/contributions.npz") as data:
    viewers = data["viewers"].tolist()
with np.load(runs / "repeat-readout/occurrences.npz") as data:
    np.testing.assert_array_equal(data["keys"], roster.object)
    np.testing.assert_array_equal(data["viewers"], viewers)
    cached_repeats = data["codes"].shape[2]
assert not roster.object.duplicated().any()
selected = rows[rows.viewer.isin(viewers)].merge(roster, on="object", validate="many_to_one")
assert not selected.duplicated(["viewer","row"]).any()
assert selected[["static","dynamic"]].notna().all().all()
# Detect conflicts with any other row in this calibrated cohort, including training data.
cohort = rows[rows.viewer.isin(viewers)]
for stream in ["static","dynamic"]:
    repeated = cohort.loc[cohort[stream].duplicated(keep=False),stream]
    assert not selected[stream].isin(repeated).any()
counts = selected.groupby(["category","panel","object","viewer"]).size().unstack("viewer")
assert len(counts)==244 and counts.notna().all().all() and len(viewers)==10
assert counts.nunique(axis=1).eq(1).all()
objects = counts.min(axis=1).rename("distinct_rows_per_viewer").reset_index()
objects.to_csv(here/"objects.csv",index=False)
galleries = objects.groupby(["category","panel"]).distinct_rows_per_viewer.agg(["size","min","max"])
assert len(galleries)==122 and galleries["size"].eq(2).all()
print(objects.groupby(["panel","distinct_rows_per_viewer"]).size())
print("cached repeats per viewer and target:", cached_repeats)
