"""Does the diffusion decoder add anything over retrieval? For each test object, take the k training shapes whose
CLIP vectors are nearest the EEG-decoded CLIP vector (cosine) and score them exactly like generated samples: mean
Chamfer to every test object, rank of the true object among 144, top-5, within/across-category 2AFC.

Reference conditions: shuffled-EEG nulls (same retrieval), true-CLIP retrieval (ceiling), and k random training
shapes of the true category (what category knowledge alone buys).

python scripts/retrieval_baseline.py --real ~/3deeg-runs/ens12/ens.npz --nulls ~/3deeg-runs/ens12/ens_perm*.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from n3d.attr_probe import load
from n3d.data import load_bundle


def cd_rows(A, B, n=512, seed=0):
    """Chamfer (sum of both directions, squared) between every cloud in A and every cloud in B."""
    rng = np.random.default_rng(seed)
    A = torch.tensor(A[:, rng.choice(A.shape[1], n, replace=False)])
    B = torch.tensor(B[:, rng.choice(B.shape[1], n, replace=False)])
    out = np.zeros((len(A), len(B)), np.float32)
    for i in range(len(A)):
        d = torch.cdist(A[i:i + 1].expand(len(B), -1, -1), B) ** 2
        out[i] = (d.amin(2).mean(1) + d.amin(1).mean(1)).numpy()
    return out


def score(C, cat):
    """C (144 test-predictions, 144 test-objects): mean Chamfer of each prediction to each object."""
    dg = np.diag(C)
    rank = (C < dg[:, None]).sum(1) + 1
    same = cat[:, None] == cat[None, :]
    np.fill_diagonal(same, False)
    diff = cat[:, None] != cat[None, :]
    return {"cd": float(dg.mean()), "mean_rank": float(rank.mean()), "top5": float((rank <= 5).mean()),
            "within": float((dg[:, None] < C)[same].mean()), "across": float((dg[:, None] < C)[diff].mean())}


def nearest(P, Y, k):
    P = P - P.mean(0)
    Y = Y - Y.mean(0)
    S = (P / np.linalg.norm(P, axis=1, keepdims=True)) @ (Y / np.linalg.norm(Y, axis=1, keepdims=True)).T
    return np.argsort(-S, 1)[:, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--nulls", nargs="+", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    b = load_bundle(None, ("sub01",))
    _, splits, T = load(["sub01"])
    tr, te = splits["train"], splits["test"]
    cat = T["_cat"][te]
    cache = Path(a.real).with_name("train_test_cd512.npy")
    if cache.exists():
        D = np.load(cache)
    else:
        D = cd_rows(b.points[tr], b.points[te])  # (504 train, 144 test)
        np.save(cache, D)
    Ytr = T["clip"][tr]

    def retrieved(idx):  # idx (144, k) train indices -> (144, 144) mean Chamfer
        return D[idx].mean(1)

    res = {}
    for k in a.k:
        for nm, f in [("real", a.real)] + [(f"null{i}", f) for i, f in enumerate(a.nulls)]:
            d = np.load(f)
            assert (d["obj"] == te).all()
            res[f"{nm}_k{k}"] = score(retrieved(nearest(d["clip"], Ytr, k)), cat)
        res[f"trueclip_k{k}"] = score(retrieved(nearest(T["clip"][te], Ytr, k)), cat)
        rng = np.random.default_rng(0)
        tcat = T["_cat"][tr]
        reps = [score(retrieved(np.stack([rng.choice(np.where(tcat == c)[0], k, replace=False) for c in cat])), cat)
                for _ in range(20)]
        res[f"category_k{k}"] = {m: float(np.mean([r[m] for r in reps])) for m in reps[0]}

        nl = [res[f"null{i}_k{k}"] for i in range(len(a.nulls))]
        print(f"--- k = {k} retrieved training shapes")
        for m, sg in [("cd", -1), ("mean_rank", -1), ("top5", 1), ("within", 1), ("across", 1)]:
            v = np.array([x[m] for x in nl])
            r = res[f"real_k{k}"][m]
            p = (1 + (sg * v >= sg * r).sum()) / (1 + len(v))
            print(f"{m:9s} EEG {r:.4f}  null {v.mean():.4f}±{v.std():.4f} (p={p:.3f})  "
                  f"true-CLIP {res[f'trueclip_k{k}'][m]:.4f}  category-only {res[f'category_k{k}'][m]:.4f}")
    out = a.out or str(Path(a.real).with_name("retrieval_baseline.json"))
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
