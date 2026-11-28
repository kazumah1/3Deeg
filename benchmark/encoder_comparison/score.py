"""Score one frozen hard movie choice per query. Requires Python 3 and NumPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(submission, folder):
    rows = load_rows(folder / "queries.csv")
    cases = [r["query"] for r in rows]
    peers = [[r[f"candidate_{n}"] for n in range(1, 5)] for r in rows]
    picks = load_rows(submission)
    mapping = {r["query"]: r["picked_movie"] for r in picks}
    if len(picks) != len(mapping) or set(mapping) != set(cases):
        raise ValueError("Submit exactly one row per query in queries.csv.")
    chosen = [mapping[k] for k in cases]
    if any(p not in options for p, options in zip(chosen, peers)):
        raise ValueError("Each picked_movie must be one of that query's four candidates.")
    data = load_rows(folder / "grading.csv")
    refs = load_rows(folder / "baseline.csv")
    baseline = {r["query"]:r["picked_movie"] for r in refs}
    cats = np.array([r["category"] for r in rows])
    truth = np.array([r["target_object"] for r in rows])
    answer = np.array(chosen)
    old = np.array([baseline[q] for q in cases])
    assert len(rows) in (40,244) and len(set(cats))*4==len(rows) and len(set(cases))==len(rows)
    groups = np.stack([np.flatnonzero(cats==c) for c in sorted(set(cats))])
    for group in groups:
        assert len(group)==4 and all(set(peers[i])==set(truth[group]) for i in group)
    draws = np.random.default_rng(291573).integers(len(groups),size=(10000,len(groups)))
    corrected = (answer==truth)&(old!=truth)
    lost = (answer!=truth)&(old==truth)
    out = dict(objects=len(cases),correct=int((answer==truth).sum()),baseline_correct=int((old==truth).sum()),
               corrected=int(corrected.sum()),previously_correct_lost=int(lost.sum()))
    for sample in ["primary","second"]:
        costs = {(r["query"],r["movie"]):float(r["loss"]) for r in data if r["sample"]==sample}
        prior = {r["query"]:float(r["unchanged"]) for r in data if r["sample"]==sample}
        own = np.array([costs[q,p] for q,p in zip(cases,answer)])
        previous = np.array([costs[q,p] for q,p in zip(cases,old)])
        exchanged = np.empty(len(cases))
        for group in groups:
            for i in group:
                exchanged[i] = np.mean([costs[cases[i],answer[j]] for j in group if i!=j])
        result = dict(corrections_lowering_error=int((corrected&(own<previous)).sum()),
                      corrections_raising_error=int((corrected&(own>previous)).sum()))
        for label, ref in [("existing_encoder",previous),("exchanged_queries",exchanged),
                           ("unchanged_shape",np.array([prior[q] for q in cases]))]:
            a,b = own[groups].mean(1),ref[groups].mean(1)
            pct = 100*(1-a[draws].mean(1)/b[draws].mean(1))
            result[label] = [100*(1-a.mean()/b.mean()),*np.quantile(pct,[.005,.995])]
        out[sample] = result
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("submission",type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.submission,Path(__file__).resolve().parent),indent=2))
