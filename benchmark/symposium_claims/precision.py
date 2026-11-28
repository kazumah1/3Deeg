"""Refine the Monte Carlo sign tests and quantify simulation error."""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from replay import ROOT, calculate, holm, load_costs

DRAWS = 1999999
BLOCK = 8192


def bounds(hits, count, z):
    p = hits / count
    center = p + z*z / (2*count)
    radius = z * np.sqrt((p*(1-p) + z*z/(4*count))/count)
    scale = 1 + z*z/count
    return np.maximum(0, (center-radius)/scale), np.minimum(1, (center+radius)/scale)


def refine(directory):
    claims = calculate(directory)
    ledger = load_costs(directory)
    components = [v for c in claims for v in c["comparisons"]]
    sampled = [v for v in components if v["categories"] > 12]
    z = NormalDist().inv_cdf(1-.01/(2*len(sampled)))
    estimates = {v["id"]: [v["sign_p"]]*3 for v in components}
    errors = {v["id"]: 0. for v in components}
    for size in sorted({v["categories"] for v in sampled}):
        group = [v for v in sampled if v["categories"] == size]
        diff = []
        for v in group:
            rows = ledger[v["id"]]
            a, b = np.array([rows[k] for k in sorted(rows)]).T
            diff.append(b-a)
        matrix = np.stack(diff, axis=1)
        threshold = abs(matrix.mean(0))-1e-14
        hits = np.zeros(len(group), dtype=int)
        rng = np.random.default_rng(261144)
        for i in range(0, DRAWS, BLOCK):
            signs = rng.integers(0, 2, size=(min(BLOCK,DRAWS-i),size), dtype=np.int8)*2-1
            hits += np.count_nonzero(abs(signs @ matrix / size) >= threshold, axis=0)
        low, high = bounds(hits, DRAWS, z)
        ps = (hits+1)/(DRAWS+1)
        for v,p,l,h in zip(group, ps, low, high, strict=True):
            estimates[v["id"]] = [p,l,h]
            errors[v["id"]] = (p*(1-p)/DRAWS)**.5
    joined = np.array([np.max([estimates[v["id"]] if v["gain"] > 0 else [1,1,1]
                                for v in c["comparisons"]],axis=0) for c in claims])
    adjusted = np.stack([holm(x) for x in joined.T],axis=1)
    return dict(draws=DRAWS, seed=261144, sampled_components=len(sampled),
                components={k:dict(p=v[0],low=v[1],high=v[2],mc_se=errors[k]) for k,v in estimates.items()},
                claims={c["key"]:dict(raw_p=j[0],adjusted_p=a[0],mc_low=a[1],mc_high=a[2])
                        for c,j,a in zip(claims,joined,adjusted,strict=True)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=refine(ROOT)
    path=ROOT/"precision.json"
    if args.check:
        old=json.loads(path.read_text())
        for k in ("draws","seed","sampled_components"):
            assert old[k]==result[k]
        for name in ("claims","components"):
            assert old[name].keys()==result[name].keys()
            for k,row in result[name].items():
                for field,val in row.items():
                    np.testing.assert_allclose(val,old[name][k][field],rtol=0,atol=1e-12)
    else:path.write_text(json.dumps(result,indent=2)+"\n")
    for key,d in result["claims"].items():
        print(f'{key:18s}  {d["adjusted_p"]:.5f} [{d["mc_low"]:.5f}, {d["mc_high"]:.5f}]')
