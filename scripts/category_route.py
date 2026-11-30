"""Is the category bottleneck a readout problem? Direct EEG -> category classifier (ridge on one-hot, grand average,
alpha on val) vs the category implied by EEG -> CLIP regression (nearest training-category CLIP centroid). Then the
classifier's top category drives retrieval (k random training shapes of the predicted category), scored like
generation, against label-permutation nulls.

python scripts/category_route.py --participants sub01 ... sub12 --ens ~/3deeg-runs/ens12/ens.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import ALPHAS, Ridge, datasets, full_features, load, window_features

STREAMS = {"stat": ("stat", 75, 50), "dynwin": ("dyn", 25, 100), "full": None}


def scores_for(F, b, splits, Ytr_onehot, perm=None):
    (_, Xtr, otr, Xva, Xte), = list(datasets(F, b, splits, "grand"))
    Y = Ytr_onehot[otr] if perm is None else Ytr_onehot[perm]
    m = Ridge(Xtr)
    cat_va = b.obj_cat[splits["val"]]
    best = max(ALPHAS, key=lambda al: (m.predict(Y, [Xva], al)[0].argmax(1) == cat_va).mean()
               + 1e-3 * _rank_score(m.predict(Y, [Xva], al)[0], cat_va))
    Sva, Ste = m.predict(Y, [Xva, Xte], best)
    return best, Sva, Ste


def _rank_score(S, cat):  # mean reciprocal rank, a tie-breaker for alpha
    r = (S > S[np.arange(len(S)), cat][:, None]).sum(1) + 1
    return (1 / r).mean()


def acc(S, cat):
    r = (S > S[np.arange(len(S)), cat][:, None]).sum(1) + 1
    return {"top1": float((r == 1).mean()), "top5": float((r <= 5).mean()), "mean_rank": float(r.mean())}


def z(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", required=True)
    ap.add_argument("--ens", required=True, help="EEG->CLIP test predictions (npz with clip, obj)")
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    onehot = np.eye(72)[b.obj_cat]
    cat_te = b.obj_cat[te]
    feats = {k: (full_features(b) if v is None else window_features(b, *v)) for k, v in STREAMS.items()}
    res = {}

    # CLIP-regression route: nearest category centroid in CLIP space
    C = T["clip"]
    cent = np.stack([C[tr][b.obj_cat[tr] == c].mean(0) for c in range(72)])
    P = np.load(a.ens)["clip"]
    cn = lambda X: (X - C[tr].mean(0)) / np.linalg.norm(X - C[tr].mean(0), axis=1, keepdims=True)
    S_clip = cn(P) @ cn(cent).T
    res["clip_regression"] = acc(S_clip, cat_te)
    print("EEG->CLIP (ens12) category:", res["clip_regression"])

    real = {}
    for k, F in feats.items():
        al, Sva, Ste = scores_for(F, b, splits, onehot)
        real[k] = (Sva, Ste)
        res[f"clf_{k}"] = {"alpha": al, "val": acc(Sva, b.obj_cat[va]), "test": acc(Ste, cat_te)}
        print(f"classifier {k}: alpha {al:g} val {res[f'clf_{k}']['val']} test {res[f'clf_{k}']['test']}")
    # ensemble chosen on val among stream subsets
    import itertools
    combos = [c for r in (2, 3) for c in itertools.combinations(feats, r)]
    vals = {c: acc(sum(z(real[s][0]) for s in c), b.obj_cat[va])["top1"] for c in combos}
    bestc = max(vals, key=vals.get)
    Ste = sum(z(real[s][1]) for s in bestc)
    res["clf_ens"] = {"streams": list(bestc), "val_top1": vals[bestc], "test": acc(Ste, cat_te)}
    print(f"classifier ensemble {bestc}: val top1 {vals[bestc]:.3f} test {res['clf_ens']['test']}")
    res["clf_plus_clip"] = acc(z(Ste) + z(S_clip), cat_te)
    print("classifier ens + CLIP-regression scores:", res["clf_plus_clip"])

    # nulls: permute category labels across training objects (same perm for every stream)
    nulls = []
    for p in range(a.n_perm):
        perm = np.random.default_rng(p).permutation(tr)  # grand-mode training rows are ordered as splits["train"]
        S = sum(z(scores_for(feats[s], b, splits, onehot, perm)[2]) for s in bestc)
        nulls.append(acc(S, cat_te))
    for m in ("top1", "top5", "mean_rank"):
        v = np.array([x[m] for x in nulls])
        r = res["clf_ens"]["test"][m]
        sg = -1 if m == "mean_rank" else 1
        print(f"  null {m}: {v.mean():.3f}±{v.std():.3f}  real {r:.3f}  p={(1 + (sg * v >= sg * r).sum()) / (1 + len(v)):.3f}")
    res["clf_ens_nulls"] = nulls

    # retrieval driven by predicted category vs CLIP-regression's predicted category
    D = np.load(Path(a.ens).with_name("train_test_cd512.npy"))  # (504 train, 144 test), from retrieval_baseline.py
    tcat = b.obj_cat[tr]
    from scripts.retrieval_baseline import score
    rng = np.random.default_rng(0)

    def retr(pred_cat):
        reps = []
        for _ in range(20):
            idx = np.stack([rng.choice(np.where(tcat == c)[0], a.k, replace=False) for c in pred_cat])
            reps.append(score(D[idx].mean(1), cat_te))
        return {m: float(np.mean([r[m] for r in reps])) for m in reps[0]}
    res["retr_clf"] = retr(Ste.argmax(1))
    res["retr_clipcat"] = retr(S_clip.argmax(1))
    res["retr_both"] = retr((z(Ste) + z(S_clip)).argmax(1))
    for k in ("retr_clf", "retr_clipcat", "retr_both"):
        print(k, {m: round(v, 4) for m, v in res[k].items()})
    out = Path(a.ens).with_name("category_route.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
