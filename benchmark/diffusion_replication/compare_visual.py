"""Compare two visual paths only when all per-object grading baselines match."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def compare():
    source = HERE / "visual-costs.csv"
    refs = json.loads((HERE.parent / "symposium_claims/claims.json").read_text())["source_sha256"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == refs["eeg-learned-category-average/direct-video/fusion-losses.csv"]
    with source.open() as f:
        visual = {(r["arm"], r["category"], r["object"]): r for r in csv.DictReader(f)}
    with (HERE / "object-scores.csv").open() as f:
        eeg = {(r["panel"], r["category"], r["object"]): r for r in csv.DictReader(f) if r["sample"] == "primary"}
    assert len(eeg) == len(visual) == 244 and set(eeg) == set(visual)
    worst = max(abs(float(eeg[k]["average"]) - float(visual[k]["average"])) for k in eeg)
    result = dict(objects=len(eeg), maximum_baseline_error=worst, comparable=worst <= 1e-8)
    for (panel, category, name), row in visual.items():
        peer = panel, category, row["donor"]
        assert peer in visual and name != row["donor"] and visual[peer]["donor"] == name
    if not result["comparable"]:
        return result
    for panel in ["new", "original"]:
        means = []
        for category in sorted({key[1] for key in eeg}):
            keys = [k for k in eeg if k[:2] == (panel, category)]
            assert len(keys) == 2
            means.append([np.mean([float(visual[k]["outline"]) for k in keys]),
                          np.mean([float(eeg[k]["movie"]) for k in keys])])
        silhouette, movie = np.array(means).T
        boot = np.random.default_rng(261135).integers(61, size=(10000, 61))
        sampled = 100 * (1 - silhouette[boot].mean(1) / movie[boot].mean(1))
        result[panel] = [float(100 * (1 - silhouette.mean() / movie.mean())), *np.quantile(sampled, [.005, .995])]
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
