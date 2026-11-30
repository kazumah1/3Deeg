"""Signal-side test: does weighting participants by their reliability beat the equal-weight grand average?

Each participant's reliability = 5-fold cross-validated EEG -> CLIP 2AFC on TRAINING objects only (ridge, static
window). Weighting schemes (equal, linear in 2AFC-0.5, squared, top-k) are compared on val; the val-best is reported
on test (early or late fusion, whichever wins on val), against shuffled-target nulls. Also: average of per-participant ridge
predictions (late fusion) instead of averaging EEG (early fusion).

python scripts/weighted_grand.py --participants sub01 ... sub12 --out ~/3deeg-runs/wgrand
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import ALPHAS, Ridge, _avg, _zscore_per_sub, load, pair_2afc, window_features


def fit_eval(Xtr, Ytr, Xva, Yva, Xte):
    m = Ridge(Xtr)
    va = {al: pair_2afc(m.predict(Ytr, [Xva], al)[0], Yva)["2afc"] for al in ALPHAS}
    al = max(va, key=va.get)
    Pva, Pte = m.predict(Ytr, [Xva, Xte], al)
    return al, va[al], Pva, Pte


def cv_2afc(X, Y, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    out = {}
    for al in ALPHAS:
        P = np.zeros_like(Y)
        for f in range(folds):
            te = idx[f::folds]
            tr = np.setdiff1d(idx, te)
            P[te] = Ridge(X[tr]).predict(Y[tr], [X[te]], al)[0]
        out[al] = pair_2afc(P, Y)["2afc"]
    return max(out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", required=True)
    ap.add_argument("--start", type=int, default=75)
    ap.add_argument("--width", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Y = T["clip"]
    F = _zscore_per_sub(window_features(b, "stat", a.start, a.width), b, tr)
    subs = np.unique(b.trial_sub)
    A = {s: {k: _avg(F, b.trial_obj, splits[k], b.trial_sub == s) for k in ("train", "val", "test")} for s in subs}

    rel = {int(s): cv_2afc(A[s]["train"], Y[tr]) for s in subs}
    print("per-participant CV 2AFC (train objects only):", {k: round(v, 3) for k, v in rel.items()})
    r = np.array([rel[int(s)] for s in subs])
    order = np.argsort(-r)
    schemes = {"equal": np.ones(len(subs)), "linear": np.clip(r - 0.5, 0, None),
               "squared": np.clip(r - 0.5, 0, None) ** 2}
    for k in (3, 6, 9):
        w = np.zeros(len(subs)); w[order[:k]] = 1; schemes[f"top{k}"] = w

    def weighted(w, split):
        return sum(wi * A[s][split] for wi, s in zip(w / w.sum(), subs))

    res = {"reliability": rel, "schemes": {}}
    for nm, w in schemes.items():
        al, v, _, Pte = fit_eval(weighted(w, "train"), Y[tr], weighted(w, "val"), Y[va], weighted(w, "test"))
        t = pair_2afc(Pte, Y[te])["2afc"]
        res["schemes"][nm] = {"weights": (w / w.sum()).round(3).tolist(), "alpha": al, "val": v, "test": t}
        print(f"early fusion {nm:8s}: val {v:.3f} test {t:.3f}")
    # late fusion: average per-participant predictions (z-scored), weights by scheme
    for nm in ("equal", "linear", "squared"):
        w = schemes[nm]
        Pv, Pt = 0, 0
        for wi, s in zip(w / w.sum(), subs):
            if wi == 0:
                continue
            _, _, pv, pt = fit_eval(A[s]["train"], Y[tr], A[s]["val"], Y[va], A[s]["test"])
            zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
            Pv, Pt = Pv + wi * zz(pv), Pt + wi * zz(pt)
        v, t = pair_2afc(Pv, Y[va])["2afc"], pair_2afc(Pt, Y[te])["2afc"]
        res["schemes"][f"late_{nm}"] = {"val": v, "test": t}
        print(f"late fusion  {nm:8s}: val {v:.3f} test {t:.3f}")

    best = max(res["schemes"], key=lambda k: res["schemes"][k]["val"])
    late = best.startswith("late_")
    w = schemes[best.removeprefix("late_")]
    w = w / w.sum()
    print(f"val-selected scheme: {best} (test {res['schemes'][best]['test']:.3f}; equal {res['schemes']['equal']['test']:.3f})")
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()

    def predict(Ytr):  # test predictions of the selected scheme for given training targets
        if not late:
            return fit_eval(weighted(w, "train"), Ytr, weighted(w, "val"), Y[va], weighted(w, "test"))[3]
        return sum(wi * zz(fit_eval(A[s]["train"], Ytr, A[s]["val"], Y[va], A[s]["test"])[3])
                   for wi, s in zip(w, subs) if wi > 0)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ybar, sd = Y[tr].mean(0), (Y[tr] - Y[tr].mean(0)).std()
    nulls = []
    for p in [None] + list(range(a.n_perm)):
        Ytr = Y[tr] if p is None else Y[np.random.default_rng(p).permutation(tr)]  # same shuffle for every participant
        Pte = predict(Ytr)
        Z = Pte - Pte.mean(0)
        X = ybar + Z / Z.std() * sd  # rescale to training CLIP spread, as for ens12
        name = "wg" if p is None else f"wg_perm{p}"
        np.savez(out / f"{name}.npz", clip=X.astype(np.float32), obj=te)
        if p is not None:
            nulls.append(pair_2afc(Pte, Y[te])["2afc"])
    print(f"nulls test 2AFC {np.mean(nulls):.3f}+-{np.std(nulls):.3f}")
    res.update(selected=best, null_test=nulls)
    json.dump(res, open(out / "weighted_grand.json", "w"), indent=1)


if __name__ == "__main__":
    main()
