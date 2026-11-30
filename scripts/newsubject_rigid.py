"""New participant, rigid alignment: map the newcomer's features onto each other person's with a shift, rotation and
one scale (orthogonal Procrustes, fit on the k calibration objects), then apply that person's full decoder.

Contrast with scripts/newsubject.py, whose free-form ridge map (feature -> feature) overfit at small k. Rigid alignment
has far fewer effective degrees of freedom. Same leave-one-participant-out setup, streams, calibration draws and test
score (newcomer's own test CLIP 2AFC). group = others' decoders on unaligned features (k = 0 reference, 0.605).

python scripts/newsubject_rigid.py --out ~/3deeg-runs/newsub
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes

from n3d.attr_probe import Ridge, _avg, _zscore_per_sub, load, pair_2afc
from scripts.late_fusion import STREAMS
from scripts.newsubject import cv_alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--ks", type=int, nargs="+", default=[24, 72, 144, 288, 504])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, te = splits["train"], splits["test"]
    Y = T["clip"]
    subs = list(np.unique(b.trial_sub))
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    X = {}
    for k, fn in STREAMS.items():
        F = _zscore_per_sub(fn(b), b, tr)
        for s in subs:
            X[k, s] = {sp: _avg(F, b.trial_obj, splits[sp], b.trial_sub == s) for sp in ("train", "test")}
    dec = {}
    for k in STREAMS:
        for s in subs:
            m, al = Ridge(X[k, s]["train"]), cv_alpha(X[k, s]["train"], Y[tr])
            dec[k, s] = (lambda Xn, m=m, al=al: m.predict(Y[tr], [Xn], al)[0])
    res = {"group_k0": float(np.mean([pair_2afc(sum(zz(sum(zz(dec[k, u](X[k, t]["test"])) for u in subs if u != t))
                                                    for k in STREAMS), Y[te])["2afc"] for t in subs])), "k": {}}
    print("group, k=0:", res["group_k0"], flush=True)
    for kk in a.ks:
        rows = []
        for t in subs:
            for d in range(a.draws if kk < len(tr) else 1):
                cal = np.sort(np.random.default_rng(100 * d + int(t)).choice(len(tr), kk, replace=False))
                P = 0
                for k in STREAMS:
                    At = X[k, t]["train"][cal]
                    mt = At.mean(0)
                    Pk = 0
                    for u in subs:
                        if u == t:
                            continue
                        Au = X[k, u]["train"][cal]
                        mu = Au.mean(0)
                        R, sc = orthogonal_procrustes(At - mt, Au - mu)  # newcomer -> source u
                        s = sc / ((At - mt) ** 2).sum()
                        Pk = Pk + zz(dec[k, u](s * (X[k, t]["test"] - mt) @ R + mu))
                    P = P + zz(Pk)
                rows.append({"t": int(t), "draw": d, "rigid": pair_2afc(P, Y[te])["2afc"]})
        res["k"][str(kk)] = {"rigid": float(np.mean([r["rigid"] for r in rows])), "rows": rows}
        print(f"k={kk}: rigid {res['k'][str(kk)]['rigid']:.3f}", flush=True)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "newsubject_rigid.json", "w"), indent=1)


if __name__ == "__main__":
    main()
