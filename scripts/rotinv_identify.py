"""Is generated-shape identity just orientation? Re-score identification with Chamfer minimised over the 24
axis-aligned rotations (removes upright-vs-lying / axis-permutation differences between siblings), optionally
also after per-cloud scale normalisation. Compares real vs null prediction files.

python scripts/rotinv_identify.py ~/3deeg-runs/ens12/pred_test_k5_s100_cf_ens.npz ~/3deeg-runs/ens12/pred_test_k5_s100_cf_ens_perm*.npz
"""
import itertools
import json
import sys

import numpy as np
import torch
from n3d.data import load_bundle


def rotations():
    R = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            M[range(3), perm] = signs
            if np.linalg.det(M) > 0:
                R.append(M)
    return torch.tensor(np.stack(R), dtype=torch.float32)  # 24


def prep(x, n, rng, scale):
    x = x[:, rng.choice(x.shape[1], n, replace=False)]
    x = x - x.mean(1, keepdims=True)
    if scale:
        x = x / np.sqrt((x ** 2).sum(-1).mean(1))[:, None, None]
    return torch.tensor(x, dtype=torch.float32)


def cd(P, G):  # P (a,n,3), G (b,n,3) -> (a,b)
    out = torch.empty(len(P), len(G))
    for i in range(len(P)):
        d = torch.cdist(P[i:i + 1].expand(len(G), -1, -1), G) ** 2
        out[i] = d.amin(2).mean(1) + d.amin(1).mean(1)
    return out


def scores(f, cat, R, n=384, scale=False):
    d = np.load(f)
    rng = np.random.default_rng(0)
    G = prep(d["gt"].astype(np.float32), n, rng, scale)
    P = prep(d["pred"][:, 0].astype(np.float32), n, rng, scale)
    plain = cd(P, G)
    rot = torch.stack([cd(P @ r.T, G) for r in R]).amin(0)
    res = {}
    for nm, C in (("plain", plain), ("rotinv", rot)):
        C = C.numpy()
        dg = np.diag(C)
        rank = (C < dg[:, None]).sum(1) + 1
        same = cat[:, None] == cat[None, :]
        np.fill_diagonal(same, False)
        diff = cat[:, None] != cat[None, :]
        res[nm] = {"mean_rank": float(rank.mean()), "top5": float((rank <= 5).mean()),
                   "within": float((dg[:, None] < C)[same].mean()), "across": float((dg[:, None] < C)[diff].mean())}
    return res


def main():
    files = sys.argv[1:]
    b = load_bundle(None, ("sub01",))
    R = rotations()
    for scale in (False, True):
        rows = {}
        for f in files:
            obj = np.load(f)["obj"]
            rows[f] = scores(f, b.obj_cat[obj], R, scale=scale)
        real, nulls = rows[files[0]], [rows[f] for f in files[1:]]
        print(f"--- scale-normalised: {scale}  (real vs {len(nulls)} nulls; sample 0, 384 pts)")
        for nm in ("plain", "rotinv"):
            for k in ("mean_rank", "top5", "within", "across"):
                v = np.array([x[nm][k] for x in nulls])
                print(f"{nm:7s} {k:9s} real {real[nm][k]:.3f}  null {v.mean():.3f}±{v.std():.3f}  (range {v.min():.3f}-{v.max():.3f})")
        json.dump(rows, open(files[0].replace(".npz", f"_rotinv_scale{int(scale)}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
