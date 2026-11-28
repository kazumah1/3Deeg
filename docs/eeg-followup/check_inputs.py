"""Verify the prepared fitting/forecast split using only project-local files."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/diffusion-replication"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify():
    manifest = json.loads((RUN / "inputs.json").read_text())
    for filename, expected in manifest["files"].items():
        assert digest(RUN / filename) == expected, filename
    packed = ROOT / "data/neuro-3d/packed"
    for filename, expected in manifest["sources"].items():
        assert digest(packed / filename) == expected, filename
    with (RUN.parent / "two-box-resplit/split.csv").open() as src:
        rows = list(csv.DictReader(src))
    names = json.loads((packed / "objects.json").read_text())["objects"]
    assert names == [r["object"] for r in rows] and len(set(names)) == len(names) == 720
    assert all(int(row["index"]) == i for i, row in enumerate(rows))
    table = {row["object"]: row for row in rows}
    counts = Counter(r["role"] for r in rows)
    assert counts == {"train": 305, "validation": 61, "new": 122, "original": 122, "excluded": 110}
    eeg_ids = manifest["viewers"]
    assert eeg_ids == [1, 2, 3, 4, 5, 6, 8, 10, 11, 12]
    with gzip.open(RUN.parent / "repeat-gallery/source-hashes.csv.gz", "rt") as src:
        recordings = [r for r in csv.DictReader(src) if int(r["viewer"]) in eeg_ids]
    assert len(recordings) == 17280
    for stream in ["static", "dynamic"]:
        assert len({r[stream] for r in recordings}) == len(recordings)
    repeat_counts = Counter((int(r["viewer"]), r["object"]) for r in recordings)
    with np.load(RUN / "fit.npz", allow_pickle=False) as fit, np.load(RUN / "query.npz", allow_pickle=False) as query:
        assert set(fit.files) == {"ids", "points", "video"}
        assert set(query.files) == {"ids", "categories", "panels", "eeg", "timing", "movie"}
        assert set(fit["ids"]) == {k for k, r in table.items() if r["role"] == "train"}
        assert set(query["ids"]) == {k for k, r in table.items() if r["role"] in {"original", "new"}}
        assert len(set(query["ids"])) == len(query["ids"]) and not set(fit["ids"]) & set(query["ids"])
        assert fit["points"].shape == (305, 8192, 3)
        for k in ["eeg", "timing", "movie"]:
            assert query[k].shape == (244, 1024) and np.isfinite(query[k]).all()
        video = np.load(packed / "clip_video.npy", mmap_mode="r")
        for ids, vectors in [(fit["ids"], fit["video"]), (query["ids"], query["movie"])]:
            ix = [int(table[obj]["index"]) for obj in ids]
            np.testing.assert_array_equal(vectors, video[ix].astype(np.float32))
        groups = Counter()
        for obj, category, panel in zip(query["ids"], query["categories"], query["panels"], strict=True):
            assert (table[obj]["category"], table[obj]["role"]) == (category, panel)
            assert all(repeat_counts[viewer, obj] == int(table[obj]["records_per_viewer"]) for viewer in eeg_ids)
            groups[category, panel] += 1
        assert len(groups) == 122 and set(groups.values()) == {2}
    return {"roles": dict(counts), "calibrated_viewers": eeg_ids, "unique_records_per_stream": len(recordings),
            "paired_categories_per_panel": 61, "code_vectors_per_source": 244,
            "verification": "Exact role/ID joins, disjoint fitting targets, source hashes and movie identity passed."}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
