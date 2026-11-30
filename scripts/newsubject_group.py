"""New participant: other people's decoders (no calibration) combined with the newcomer's own few-object decoder.

Leave-one-participant-out, same calibration draws and streams as scripts/newsubject.py. prior = ridge toward the mean of the 11 group decoders (fit the residual Y - group(X) on the k objects; alpha by
5-fold CV 2AFC on them), i.e. the group decoder adapted, not averaged. group = the 11 other
participants' full decoders applied to the newcomer's per-person z-scored features (k = 0 calibration). own = ridge on
the newcomer's k objects (alpha by 5-fold CV on them). group+own = z-average with weight w on own, w chosen by 5-fold CV
2AFC on the k calibration objects (group predictions on them are free: the group never saw the newcomer).
Also: the 11-person late fusion itself (scripts/late_fusion.py weights from train CV of the sources) applied to the
newcomer, to see how close one new person gets to the group's own test score.

python scripts/newsubject_group.py --out ~/3deeg-runs/newsub
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import Ridge, _avg, _zscore_per_sub, load, pair_2afc
from scripts.late_fusion import STREAMS
from scripts.newsubject import cv_alpha

WS = (0.0, 0.25, 0.5, 0.75, 1.0)
PRIOR_ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)


def cv_alpha_resid(X, Y, G, folds=5, seed=0):
    """alpha for ridge on the residual Y - G, scored by 5-fold CV 2AFC of G + residual fit (large alpha = group)."""
    idx = np.random.default_rng(seed).permutation(len(X))
    sc = {}
    for al in PRIOR_ALPHAS:
        P = np.zeros_like(Y)
        for f in range(folds):
            v = idx[f::folds]; r = np.setdiff1d(idx, v)
            P[v] = G[v] + Ridge(X[r]).predict(Y[r] - G[r], [X[v]], al)[0]
        sc[al] = pair_2afc(P, Y)["2afc"]
    return max(sc, key=sc.get)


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
    al = {(k, s): cv_alpha(X[k, s]["train"], Y[tr]) for k in STREAMS for s in subs}
    W = {(k, s): Ridge(X[k, s]["train"]).predict(Y[tr], [np.eye(X[k, s]["train"].shape[1])], al[k, s])[0] for k in STREAMS for s in subs}
    mu = {(k, s): Ridge(X[k, s]["train"]).predict(Y[tr], [np.zeros((1, X[k, s]["train"].shape[1]))], al[k, s])[0] for k in STREAMS for s in subs}
    lin = lambda k, u, Xn: Xn @ (W[k, u] - mu[k, u]) + mu[k, u]  # decoder of source u applied to features Xn
    res = {"k": {}}
    group_tr, group_te = {}, {}
    for t in subs:
        src = [u for u in subs if u != t]
        group_tr[t] = sum(zz(sum(zz(lin(k, u, X[k, t]["train"])) for u in src)) for k in STREAMS)
        group_te[t] = sum(zz(sum(zz(lin(k, u, X[k, t]["test"])) for u in src)) for k in STREAMS)
    res["group_k0"] = float(np.mean([pair_2afc(group_te[t], Y[te])["2afc"] for t in subs]))
    print("group, k=0:", res["group_k0"], flush=True)
    for kk in a.ks:
        rows = []
        for t in subs:
            for d in range(a.draws if kk < len(tr) else 1):
                cal = np.sort(np.random.default_rng(100 * d + int(t)).choice(len(tr), kk, replace=False))
                own_te, own_cv = 0, 0
                for k in STREAMS:
                    Xc, Yc = X[k, t]["train"][cal], Y[tr][cal]
                    a_ = cv_alpha(Xc, Yc)
                    own_te += zz(Ridge(Xc).predict(Yc, [X[k, t]["test"]], a_)[0])
                    idx = np.random.default_rng(0).permutation(kk)
                    P = np.zeros_like(Yc)
                    for f in range(5):
                        v = idx[f::5]
                        P[v] = Ridge(Xc[np.setdiff1d(idx, v)]).predict(Yc[np.setdiff1d(idx, v)], [Xc[v]], a_)[0]
                    own_cv += zz(P)
                prior_te = 0
                for k in STREAMS:  # adapt the averaged group decoder: ridge on the residual of its raw prediction
                    src = [u for u in subs if u != t]
                    gl = lambda Xn: np.mean([lin(k, u, Xn) for u in src], 0)
                    Xc, Yc = X[k, t]["train"][cal], Y[tr][cal]
                    R = Yc - gl(Xc)
                    a_ = cv_alpha_resid(Xc, Yc, gl(Xc))
                    prior_te += zz(gl(X[k, t]["test"]) + Ridge(Xc).predict(R, [X[k, t]["test"]], a_)[0])
                g_cal = group_tr[t][cal]
                w = max(WS, key=lambda w: pair_2afc(w * zz(own_cv) + (1 - w) * zz(g_cal), Y[tr][cal])["2afc"])
                rows.append({"t": int(t), "draw": d, "w": w, "own": pair_2afc(own_te, Y[te])["2afc"],
                             "group+own": pair_2afc(w * zz(own_te) + (1 - w) * zz(group_te[t]), Y[te])["2afc"],
                             "prior": pair_2afc(prior_te, Y[te])["2afc"]})
        summ = {m: float(np.mean([r[m] for r in rows])) for m in ("own", "group+own", "prior", "w")}
        res["k"][str(kk)] = {"summary": summ, "rows": rows}
        print(f"k={kk}: {summ}", flush=True)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "newsubject_group.json", "w"), indent=1)


if __name__ == "__main__":
    main()
