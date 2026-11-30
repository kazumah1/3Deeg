"""Coarse geometry code per object: a direct shape target for EEG that does not pass through CLIP.

Point cloud (pc_norm frame) -> point counts on a G^3 grid over [-1, 1]^3 -> Gaussian blur (sigma in voxels) ->
normalise to sum 1 -> sqrt (variance stabilising) -> PCA fit on TRAINING objects only -> first D components.
Rescaled so the overall spread over training objects equals the training CLIP spread (one scalar), so it can be used
in place of CLIP by late_fusion.py --target and as an extra decoder condition.

Order- and sign-invariant (unlike raw box parameters), so it is a valid ridge target.

python scripts/geo_code.py --out ~/3deeg-runs/geo           # -> geo128.npy (720, 128), geo_info.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.prim_decoder import load_objects
from n3d import config


def occupancy(p, g, sigma):
    H, _ = np.histogramdd(p, bins=g, range=[(-1, 1)] * 3)
    H = gaussian_filter(H, sigma)
    return np.sqrt(H / H.sum()).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--data-root", default=str(config.default_data_root()))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pts, clip, obj_cat, sp = load_objects(a.data_root)
    tr = sp["train"]
    O = np.stack([occupancy(p, a.grid, a.sigma) for p in pts])  # (720, g^3)
    mu = O[tr].mean(0)
    U, S, Vt = np.linalg.svd(O[tr] - mu, full_matrices=False)
    G = (O - mu) @ Vt[: a.dim].T
    ev = (S ** 2) / (S ** 2).sum()
    c_sd = (clip[tr] - clip[tr].mean(0)).std()
    G = G / (G[tr] - G[tr].mean(0)).std() * c_sd + clip[tr].mean()  # match CLIP spread; mean offset irrelevant
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"geo{a.dim}.npy", G.astype(np.float32))
    # sanity: does the code identify objects? nearest-neighbour category accuracy among test objects (leave-one-out)
    te = sp["test"]
    Z = G[te] - G[te].mean(0); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    C = Z @ Z.T; np.fill_diagonal(C, -9)
    nn_cat = float((obj_cat[te][C.argmax(1)] == obj_cat[te]).mean())
    info = {"grid": a.grid, "sigma": a.sigma, "dim": a.dim, "var_explained": float(ev[: a.dim].sum()),
            "test_loo_nn_category_acc": nn_cat}
    json.dump(info, open(out / "geo_info.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
