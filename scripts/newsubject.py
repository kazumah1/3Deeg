"""A new participant with k labelled training objects: how much do the other 11 people's data help?

Leave-one-participant-out. For target t and a random calibration set of k training objects (t's EEG for the rest is
never used):
  own      ridge t-EEG -> CLIP on the k objects only
  aligned  per source u: ridge u-features -> t-features fit on the k shared objects; map u's 504 training-object
           averages into t's feature space; train one ridge (pseudo rows of all sources + t's k real rows) -> CLIP
  both     z-average of own and aligned
  k = 0:   sources' own decoders applied directly to t's (per-person z-scored) features, averaged
Alphas come only from the k calibration objects: own by 5-fold CV 2AFC on them; aligned/map alphas by training on
pseudo rows of the other training objects and scoring 2AFC on the k real ones. Streams: the 3 late-fusion streams,
z-averaged. Score: t's test CLIP 2AFC (single person). Reference: own ridge with all 504 objects.

python scripts/newsubject.py --out ~/3deeg-runs/newsub
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import ALPHAS, Ridge, _avg, _zscore_per_sub, load, pair_2afc
from scripts.late_fusion import STREAMS

MAP_ALPHAS = (1e1, 1e2, 1e3, 1e4)


def cv_alpha(X, Y, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    best, ba = -1, None
    for al in ALPHAS:
        P = np.zeros_like(Y)
        for f in range(folds):
            te = idx[f::folds]
            tr = np.setdiff1d(idx, te)
            P[te] = Ridge(X[tr]).predict(Y[tr], [X[te]], al)[0]
        s = pair_2afc(P, Y)["2afc"]
        if s > best:
            best, ba = s, al
    return ba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 24, 72, 144, 288])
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
    full_alpha = {(k, s): cv_alpha(X[k, s]["train"], Y[tr]) for k in STREAMS for s in subs}
    res = {"full": {}, "k": {}}
    for t in subs:
        res["full"][str(t)] = pair_2afc(sum(zz(Ridge(X[k, t]["train"]).predict(Y[tr], [X[k, t]["test"]],
                                                                               full_alpha[k, t])[0]) for k in STREAMS), Y[te])["2afc"]
    print("own, all 504:", np.mean(list(res["full"].values())), flush=True)
    for kk in a.ks:
        rows = []
        for t in subs:
            src = [u for u in subs if u != t]
            for d in range(a.draws if kk else 1):
                cal = np.sort(np.random.default_rng(100 * d + int(t)).choice(len(tr), kk, replace=False)) if kk else None
                P_own, P_al = 0, 0
                for k in STREAMS:
                    Xt, Xte = X[k, t]["train"], X[k, t]["test"]
                    if kk == 0:
                        P_al += zz(sum(zz(Ridge(X[k, u]["train"]).predict(Y[tr], [Xte], full_alpha[k, u])[0]) for u in src))
                        continue
                    rest = np.setdiff1d(np.arange(len(tr)), cal)
                    al = cv_alpha(Xt[cal], Y[tr][cal])
                    P_own += zz(Ridge(Xt[cal]).predict(Y[tr][cal], [Xte], al)[0])
                    best = (-1, None)
                    for ma in MAP_ALPHAS:  # map alpha and decoder alpha chosen on the k real calibration rows
                        pseudo = [Ridge(X[k, u]["train"][cal]).predict(Xt[cal], [X[k, u]["train"]], ma)[0] for u in src]
                        Xp = np.concatenate([p[rest] for p in pseudo])
                        Yp = np.tile(Y[tr][rest], (len(src), 1))
                        m = Ridge(Xp)
                        for da in ALPHAS:
                            sc = pair_2afc(m.predict(Yp, [Xt[cal]], da)[0], Y[tr][cal])["2afc"]
                            if sc > best[0]:
                                best = (sc, (ma, da))
                    ma, da = best[1]
                    pseudo = [Ridge(X[k, u]["train"][cal]).predict(Xt[cal], [X[k, u]["train"]], ma)[0] for u in src]
                    Xp = np.concatenate([*pseudo, Xt[cal]])
                    Yp = np.concatenate([np.tile(Y[tr], (len(src), 1)), Y[tr][cal]])
                    P_al += zz(Ridge(Xp).predict(Yp, [Xte], da)[0])
                r = {"t": int(t), "draw": d, "aligned": pair_2afc(P_al, Y[te])["2afc"]}
                if kk:
                    r |= {"own": pair_2afc(P_own, Y[te])["2afc"], "both": pair_2afc(zz(P_own) + zz(P_al), Y[te])["2afc"]}
                rows.append(r)
        summ = {m: float(np.mean([r[m] for r in rows])) for m in ("own", "aligned", "both") if m in rows[0]}
        res["k"][str(kk)] = {"summary": summ, "rows": rows}
        print(f"k={kk}: {summ}", flush=True)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out / "newsubject.json", "w"), indent=1)


if __name__ == "__main__":
    main()
