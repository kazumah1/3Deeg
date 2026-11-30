"""Zero-calibration EEG -> 3D for new people: every test object is decoded from ONE held-out person's EEG by the other
11 people's decoders (no labels from that person). Test object i is assigned person i mod 12, so the 144-object set
spreads evenly over all 12 newcomers. Decoders: the 3 late-fusion streams, ridge per source person (alpha by 5-fold
CV 2AFC on that person's training data), z-averaged over sources and streams.

Nulls: every source decoder refit on the same shuffled training targets (one shuffle per null). Exports <out>/ns.npz
and ns_perm{k}.npz rescaled to the training CLIP spread (as late_fusion.py), for modal_n3d.py::clipfile.

python scripts/newsubject_gen.py --out ~/3deeg-runs/nsgen
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import Ridge, _avg, _zscore_per_sub, load, pair_2afc
from scripts.late_fusion import STREAMS
from scripts.newsubject import cv_alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--n-perm", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, te = splits["train"], splits["test"]
    Y = T["clip"]
    subs = list(np.unique(b.trial_sub))
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    who = np.array([subs[i % len(subs)] for i in range(len(te))])  # newcomer assigned to each test object
    M, AL, XT = {}, {}, {}
    for k, fn in STREAMS.items():
        F = _zscore_per_sub(fn(b), b, tr)
        for s in subs:
            Xtr = _avg(F, b.trial_obj, tr, b.trial_sub == s)
            XT[k, s] = _avg(F, b.trial_obj, te, b.trial_sub == s)
            M[k, s], AL[k, s] = Ridge(Xtr), cv_alpha(Xtr, Y[tr])
        print("stream", k, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ybar, sd = Y[tr].mean(0), (Y[tr] - Y[tr].mean(0)).std()
    res = {"assignment": [int(w) for w in who], "null": []}
    for p in [None] + list(range(a.n_perm)):
        Ytr = Y[tr] if p is None else Y[np.random.default_rng(p).permutation(tr)]
        P = np.zeros((len(te), Y.shape[1]))
        for t in subs:
            m = who == t
            pt = 0
            for k in STREAMS:  # others' decoders on newcomer t's test features (all 144, z over the full set)
                pt = pt + zz(sum(zz(M[k, u].predict(Ytr, [XT[k, t]], AL[k, u])[0]) for u in subs if u != t))
            P[m] = zz(pt)[m]
        Z = P - P.mean(0)
        np.savez(out / ("ns.npz" if p is None else f"ns_perm{p}.npz"), clip=(ybar + Z / Z.std() * sd).astype(np.float32), obj=te)
        sc = pair_2afc(P, Y[te], cat=b.obj_cat[te])
        if p is None:
            res["real"] = sc
        else:
            res["null"].append(sc)
        print("real" if p is None else f"null {p}", json.dumps(sc), flush=True)
    json.dump(res, open(out / "newsubject_gen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
