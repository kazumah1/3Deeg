"""Late fusion over participants x EEG streams: one ridge (EEG -> CLIP, alpha on val) per participant per stream,
z-scored test predictions averaged with weight max(reliability - 0.5, 0), where reliability is that decoder's 5-fold
CV 2AFC on TRAINING objects only. Stream set and weighting were chosen on val (see SYMPOSIUM_RESULTS.md).

Exports <out>/lf.npz and lf_perm{k}.npz (shuffled training targets, one shuffle shared by all decoders; weights kept
from the real fit), rescaled to the training CLIP spread for the decoder.

python scripts/late_fusion.py --participants sub01 ... sub12 --out ~/3deeg-runs/lf3
python scripts/late_fusion.py --participants sub01 ... sub12 --bank --out ~/3deeg-runs/lfbank
python scripts/late_fusion.py --participants sub01 ... sub12 --trials --out ~/3deeg-runs/lf3t
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import _avg, _zscore_per_sub, full_features, load, pair_2afc, window_features
from scripts.weighted_grand import cv_2afc, fit_eval

KWIDTHS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 16.0)  # RBF length scale^2 as a multiple of the median squared training distance
KALPHAS = (1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2)
KSEL = []  # chosen (width, alpha) per fit, for the log
_KC = {}  # (id(Xtr), width) -> eigendecomposition and cross-kernels; reused across null refits (same X, new Y)


def _sqd(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)


def kfit_eval(Xtr, Ytr, Xva, Yva, Xte):
    """RBF kernel ridge, (width, alpha) picked on val 2AFC; same contract as weighted_grand.fit_eval."""
    best = None
    for wd in KWIDTHS:
        key = (Xtr.shape, Xte.shape, hash(Xtr[::97, ::31].tobytes()), hash(Xte[::7, ::31].tobytes()), wd)
        if key not in _KC:
            D = _sqd(Xtr, Xtr); g = 1.0 / (wd * np.median(D[np.triu_indices(len(D), 1)]))
            lam, Q = np.linalg.eigh(np.exp(-g * D))
            _KC[key] = (lam, Q, np.exp(-g * _sqd(Xva, Xtr)), np.exp(-g * _sqd(Xte, Xtr)))
        lam, Q, Kva, Kte = _KC[key]
        ym = Ytr.mean(0); QtY = Q.T @ (Ytr - ym)
        for al in KALPHAS:
            c = Q @ (QtY / (lam + al)[:, None])
            pv = Kva @ c + ym
            v = pair_2afc(pv, Yva)["2afc"]
            if best is None or v > best[1]:
                best = ((wd, al), v, pv, Kte @ c + ym)
    KSEL.append(best[0])
    return best

STREAMS = {"stat": lambda b: window_features(b, "stat", 75, 50), "dynwin": lambda b: window_features(b, "dyn", 25, 100),
           "full": full_features}
# selection-free bank: every static/video window, weights from train CV only (val picks nothing but ridge alphas)
BANK = {**{f"stat{t}": (lambda b, t=t: window_features(b, "stat", t, 50)) for t in range(25, 201, 25)},
        **{f"dyn{t}": (lambda b, t=t: window_features(b, "dyn", t, 100)) for t in range(0, 501, 50)},
        "full": full_features}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", required=True)
    ap.add_argument("--streams", nargs="+", default=list(STREAMS))
    ap.add_argument("--bank", action="store_true", help="use the 20-stream window bank instead of --streams")
    ap.add_argument("--trials", action="store_true", help="fit each ridge on single trials instead of object averages")
    ap.add_argument("--n-perm", type=int, default=10)
    ap.add_argument("--perm-start", type=int, default=0, help="first null seed (extend an earlier run's nulls)")
    ap.add_argument("--target", default="clip", help="'clip', or a (n_objects, D) .npy target (e.g. scripts/geo_code.py); "
                    "exports still use the npz key 'clip'")
    ap.add_argument("--crossfit", type=int, default=0,
                    help="K>0: also write <out>/crossfit_table.npy (n_objects, D): training rows predicted by K-fold "
                         "cross-fitting over training objects (same fusion, weights, rescaling), val rows = real val "
                         "readout, test rows = true targets (unused); for noise-aware decoders. Skips the nulls.")
    ap.add_argument("--kernel", action="store_true", help="RBF kernel ridge per decoder instead of linear ridge "
                    "(width and alpha on val; reliability weights still from linear CV on training objects)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fe = kfit_eval if a.kernel else fit_eval
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Y = T["clip"] if a.target == "clip" else np.load(a.target).astype(np.float32)
    assert len(Y) == len(T["clip"])
    subs = np.unique(b.trial_sub)
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    A, w = {}, {}
    streams = BANK if a.bank else {k: STREAMS[k] for k in a.streams}
    for k, fn in streams.items():
        F = _zscore_per_sub(fn(b), b, tr)
        for s in subs:
            A[k, s] = {sp: _avg(F, b.trial_obj, splits[sp], b.trial_sub == s) for sp in ("train", "val", "test")}
            if a.trials:  # single training trials (object ids kept for target lookup); weights still from averages
                m = (b.trial_sub == s) & np.isin(b.trial_obj, tr)
                A[k, s]["trials"], A[k, s]["trial_obj"] = F[m], b.trial_obj[m]
            w[k, s] = max(cv_2afc(A[k, s]["train"], Y[tr]) - 0.5, 0.0)
    tot = sum(w.values())
    print("weights:", {f"{k}/{s}": round(v / tot, 3) for (k, s), v in w.items()})

    pos = {o: i for i, o in enumerate(tr)}

    def fuse(Ytr):  # Ytr: targets for the training objects, in splits["train"] order
        Pv, Pt = 0, 0
        for key, wi in w.items():
            if wi > 0:
                if a.trials:
                    Xt, yt = A[key]["trials"], Ytr[[pos[o] for o in A[key]["trial_obj"]]]
                else:
                    Xt, yt = A[key]["train"], Ytr
                _, _, pv, pt = fe(Xt, yt, A[key]["val"], Y[va], A[key]["test"])
                Pv, Pt = Pv + wi / tot * zz(pv), Pt + wi / tot * zz(pt)
        return Pv, Pt

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ybar, sd = Y[tr].mean(0), (Y[tr] - Y[tr].mean(0)).std()
    if a.crossfit:
        folds = np.array_split(np.random.default_rng(0).permutation(len(tr)), a.crossfit)
        Pc = 0
        for key, wi in w.items():
            if wi > 0:
                P = np.zeros((len(tr), Y.shape[1]))
                for fo in folds:
                    keep = np.setdiff1d(np.arange(len(tr)), fo)
                    if a.trials:
                        mt = np.isin(A[key]["trial_obj"], tr[keep])
                        Xt, yt = A[key]["trials"][mt], Y[A[key]["trial_obj"][mt]]
                    else:
                        Xt, yt = A[key]["train"][keep], Y[tr[keep]]
                    _, _, _, P[fo] = fe(Xt, yt, A[key]["val"], Y[va], A[key]["train"][fo])
                Pc = Pc + wi / tot * zz(P)
        Pv, _ = fuse(Y[tr])
        resc = lambda P: ybar + (P - P.mean(0)) / (P - P.mean(0)).std() * sd
        T_ = Y.astype(np.float32).copy()
        T_[tr], T_[va] = resc(Pc), resc(Pv)
        np.save(out / "crossfit_table.npy", T_.astype(np.float32))
        r = {"crossfit_train_2afc": pair_2afc(Pc, Y[tr])["2afc"], "val_2afc": pair_2afc(Pv, Y[va])["2afc"], "folds": a.crossfit}
        json.dump(r, open(out / "crossfit.json", "w"), indent=1)
        print("crossfit", r)
        return
    res = {"weights": {f"{k}/{s}": v / tot for (k, s), v in w.items()}, "null_test": []}
    for p in [None] + list(range(a.perm_start, a.perm_start + a.n_perm)):
        Ytr = Y[tr] if p is None else Y[np.random.default_rng(p).permutation(tr)]
        Pv, Pt = fuse(Ytr)
        Z = Pt - Pt.mean(0)
        name = "lf" if p is None else f"lf_perm{p}"
        np.savez(out / f"{name}.npz", clip=(ybar + Z / Z.std() * sd).astype(np.float32), obj=te)
        v, t = pair_2afc(Pv, Y[va])["2afc"], pair_2afc(Pt, Y[te])["2afc"]
        if p is None:
            res.update(val=v, test=t)
            if a.kernel:
                from collections import Counter
                res["kernel_choices"] = {str(k): n for k, n in Counter(KSEL).items()}
                print("kernel (width, alpha) choices:", res["kernel_choices"])
            print(f"real: val {v:.3f} test {t:.3f}")
        else:
            res["null_test"].append(t)
    print(f"nulls test {np.mean(res['null_test']):.3f}+-{np.std(res['null_test']):.3f}")
    json.dump(res, open(out / "late_fusion.json", "w"), indent=1)


if __name__ == "__main__":
    main()
