"""Do animals transfer zero-shot without animal relatives? Hold out all 9 animal categories at once (no animal seen)
and compare with random 9-category inanimate hold-outs. Same readout as scripts/zeroshot_category.py (3-stream late
fusion, object averages, everything fit on the seen categories only).

Score per held-out test object, prediction side only (the other test objects' predictions are not all zero-shot here):
fraction of the other 143 test objects j with corr(P_i, Y_i) > corr(P_i, Y_j). Also the same objects under the
12-fold zero-shot run (zs.npz; animals held out 6 categories at a time, so other animals were seen).

python scripts/zeroshot_animals.py --zs ~/3deeg-runs/zs --n-control 10
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import _avg, _zscore_per_sub, load
from scripts.late_fusion import STREAMS
from scripts.weighted_grand import cv_2afc, fit_eval

ANIMALS = [13, 20, 23, 24, 25, 30, 35, 52, 60]  # cat elephant fish frog giraffe horse kitten shark spider
FIGURES = [40, 56, 63]  # mascot snowman teddy bear: excluded from inanimate controls


def one_sided(P, Y, idx):
    z = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    C = z(P) @ z(Y).T / P.shape[1]
    return np.array([(C[i, i] > np.delete(C[i], i)).mean() for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--zs", required=True)
    ap.add_argument("--n-control", type=int, default=10)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Y, cat = T["clip"], b.obj_cat
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    A = {}
    for k, fn in STREAMS.items():
        F = _zscore_per_sub(fn(b), b, tr)
        for s in np.unique(b.trial_sub):
            A[k, s] = {sp: _avg(F, b.trial_obj, splits[sp], b.trial_sub == s) for sp in ("train", "val", "test")}

    def holdout(hc):
        mtr, mva, mte = ~np.isin(cat[tr], hc), ~np.isin(cat[va], hc), np.isin(cat[te], hc)
        w = {key: max(cv_2afc(d["train"][mtr], Y[tr][mtr]) - 0.5, 0.0) for key, d in A.items()}
        tot = sum(w.values())
        P = np.zeros((len(te), Y.shape[1]))
        for key, wi in w.items():
            if wi > 0:
                d = A[key]
                P[mte] += wi / tot * zz(fit_eval(d["train"][mtr], Y[tr][mtr], d["val"][mva], Y[va][mva], d["test"][mte])[3])
        idx = np.where(mte)[0]
        return float(one_sided(P, Y[te], idx).mean())

    zs12 = np.load(Path(a.zs) / "zs.npz")["clip"]
    inan = np.setdiff1d(np.arange(72), ANIMALS + FIGURES)
    res = {"animals_together": holdout(ANIMALS),
           "animals_12fold": float(one_sided(zs12, Y[te], np.where(np.isin(cat[te], ANIMALS))[0]).mean())}
    print(res, flush=True)
    rng = np.random.default_rng(0)
    res["controls_together"], res["controls_12fold"] = [], []
    for k in range(a.n_control):
        hc = rng.choice(inan, len(ANIMALS), replace=False)
        res["controls_together"].append(holdout(hc))
        res["controls_12fold"].append(float(one_sided(zs12, Y[te], np.where(np.isin(cat[te], hc))[0]).mean()))
        print(k, res["controls_together"][-1], res["controls_12fold"][-1], flush=True)
    c = np.array(res["controls_together"])
    res["p_animals_vs_controls"] = float((1 + (c >= res["animals_together"]).sum()) / (1 + len(c)))
    print(json.dumps(res, indent=1))
    json.dump(res, open(Path(a.zs) / "animals.json", "w"), indent=1)


if __name__ == "__main__":
    main()
