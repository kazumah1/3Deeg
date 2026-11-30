"""Which held-out categories transfer? Per test object, CLIP 2AFC of its prediction against every other test object,
for the zero-shot readout (scripts/zeroshot_category.py, zs.npz) and the in-distribution readout (late_fusion.py lf3,
same pipeline with every category seen). Per category (2 test objects): zero-shot score, the cost of holding the
category out (in-dist minus zero-shot), and how close the category sits to the categories the zero-shot readout
trained on (cosine of its CLIP prototype to the nearest seen prototype, seen = outside its fold).

python scripts/zeroshot_transfer.py --zs ~/3deeg-runs/zs --indist ~/3deeg-runs/lf3/lf.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from n3d.attr_probe import load


def per_object_2afc(P, Y):
    z = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    C = z(P) @ z(Y).T / P.shape[1]
    d = np.diag(C)
    good = (d[:, None] + d[None, :]) > (C + C.T)
    np.fill_diagonal(good, False)
    return good.sum(1) / (len(P) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--zs", required=True)
    ap.add_argument("--indist", required=True)
    a = ap.parse_args()
    b, splits, T = load(a.participants)
    tr, te = splits["train"], splits["test"]
    Y, cat = T["clip"], b.obj_cat
    zs = np.load(Path(a.zs) / "zs.npz")["clip"]
    ind = np.load(a.indist)["clip"]
    held = json.load(open(Path(a.zs) / "zeroshot.json"))["held"]
    fold = np.zeros(72, int)
    for f, h in enumerate(held):
        fold[h] = f
    s_zs, s_in = per_object_2afc(zs, Y[te]), per_object_2afc(ind, Y[te])
    mu = Y[tr].mean(0)
    cent = np.stack([Y[tr][cat[tr] == c].mean(0) for c in range(72)]) - mu
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    S = cent @ cent.T
    near = np.array([S[c][fold != fold[c]].max() for c in range(72)])
    spread = np.array([np.linalg.norm(Y[tr][cat[tr] == c] - Y[tr][cat[tr] == c].mean(0), axis=1).mean() for c in range(72)])
    ct = cat[te]
    zc = np.array([s_zs[ct == c].mean() for c in range(72)])
    ic = np.array([s_in[ct == c].mean() for c in range(72)])
    cost = ic - zc
    res = {"n_cat": 72, "zero_shot_mean": float(zc.mean()), "indist_mean": float(ic.mean()),
           "rho_zs_vs_nearest_seen": spearmanr(zc, near), "rho_cost_vs_nearest_seen": spearmanr(cost, near),
           "rho_zs_vs_indist": spearmanr(zc, ic), "rho_zs_vs_spread": spearmanr(zc, spread)}
    res = {k: (list(map(float, v)) if isinstance(v, tuple) else v) for k, v in res.items()}
    q = np.quantile(near, [1 / 3, 2 / 3])
    res["by_nearest_seen_tertile"] = [
        {"near_range": [float(near[m].min()), float(near[m].max())], "zero_shot": float(zc[m].mean()),
         "indist": float(ic[m].mean()), "cost": float(cost[m].mean())}
        for m in (near <= q[0], (near > q[0]) & (near <= q[1]), near > q[1])]
    order = np.argsort(zc)
    nm = lambda c: f"{b.categories[c]} (zs {zc[c]:.2f}, in {ic[c]:.2f}, near {near[c]:.2f} "\
                   f"{b.categories[np.where(fold != fold[c])[0][S[c][fold != fold[c]].argmax()]]})"
    res["best"] = [nm(c) for c in order[::-1][:8]]
    res["worst"] = [nm(c) for c in order[:8]]
    print(json.dumps(res, indent=1))
    json.dump(res, open(Path(a.zs) / "transfer.json", "w"), indent=1)


if __name__ == "__main__":
    main()
