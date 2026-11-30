"""Zero-shot categories: the late-fusion EEG->CLIP readout (scripts/late_fusion.py, 3 streams, object averages) is
refit with whole categories held out. 12 folds of 6 categories; in each fold every ridge, alpha (val objects of the
seen categories) and reliability weight (train-CV on seen categories) uses only the 66 seen categories, and the 12 test
objects of the 6 held-out categories are predicted. Pooled over folds, every one of the 144 test predictions comes
from a readout that never saw EEG for its category.

Scores: CLIP 2AFC over all test pairs and within category, and 72-way category identification against CLIP category
prototypes (mean CLIP of each category's training objects; stimulus features only, no EEG). Nulls: shuffled training
targets (one shuffle per null shared by all decoders and folds), weights kept from the real fit.
Exports <out>/zs.npz and zs_perm{k}.npz rescaled like late_fusion.py, for the decoder.

python scripts/zeroshot_category.py --participants sub01 ... sub12 --out ~/3deeg-runs/zs
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import _avg, _zscore_per_sub, load, pair_2afc
from scripts.category_route import acc
from scripts.late_fusion import BANK, STREAMS
from scripts.weighted_grand import cv_2afc, fit_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", required=True)
    ap.add_argument("--folds", type=int, default=12)
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--perm-start", type=int, default=0, help="first null seed (extend an earlier run's nulls)")
    ap.add_argument("--streams", nargs="+", default=list(STREAMS), help="late-fusion STREAMS or BANK window names")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Y, cat = T["clip"], b.obj_cat
    subs = np.unique(b.trial_sub)
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    A = {}
    for k in a.streams:
        F = _zscore_per_sub({**BANK, **STREAMS}[k](b), b, tr)
        for s in subs:
            A[k, s] = {sp: _avg(F, b.trial_obj, splits[sp], b.trial_sub == s) for sp in ("train", "val", "test")}

    held = np.array_split(np.random.default_rng(0).permutation(72), a.folds)
    perms = [None] + list(range(a.perm_start, a.perm_start + a.n_perm))
    P = {p: np.zeros((len(te), Y.shape[1])) for p in perms}
    W = []
    for f, hc in enumerate(held):
        mtr, mva, mte = ~np.isin(cat[tr], hc), ~np.isin(cat[va], hc), np.isin(cat[te], hc)
        w = {key: max(cv_2afc(d["train"][mtr], Y[tr][mtr]) - 0.5, 0.0) for key, d in A.items()}
        tot = sum(w.values())
        W.append({f"{k}/{s}": v / tot for (k, s), v in w.items()})
        for p in perms:
            Ytr = Y[tr][mtr] if p is None else Y[tr][mtr][np.random.default_rng(1000 * p + f).permutation(mtr.sum())]
            acc_p = 0
            for key, wi in w.items():
                if wi > 0:
                    d = A[key]
                    _, _, _, pt = fit_eval(d["train"][mtr], Ytr, d["val"][mva], Y[va][mva], d["test"][mte])
                    acc_p = acc_p + wi / tot * zz(pt)
            P[p][mte] = acc_p
        print(f"fold {f}: held {sorted(hc.tolist())}", flush=True)

    cent = np.stack([Y[tr][cat[tr] == c].mean(0) for c in range(72)])
    mu = Y[tr].mean(0)
    cn = lambda X: (X - mu) / np.linalg.norm(X - mu, axis=1, keepdims=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sd = (Y[tr] - mu).std()
    res = {"held": [h.tolist() for h in held], "weights": W, "null": []}
    for p in perms:
        Z = P[p] - P[p].mean(0)
        np.savez(out / ("zs.npz" if p is None else f"zs_perm{p}.npz"), clip=(mu + Z / Z.std() * sd).astype(np.float32),
                 obj=te)
        r = pair_2afc(P[p], Y[te], cat=cat[te])
        r["cat"] = acc(cn(P[p]) @ cn(cent).T, cat[te])
        if p is None:
            res["real"] = r
            print("zero-shot:", json.dumps(r))
        else:
            res["null"].append(r)
            print(f"null {p}:", json.dumps(r))
    json.dump(res, open(out / "zeroshot.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
