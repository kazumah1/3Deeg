"""CD matrices for the Step-B box decoders (EEG readout -> K boxes) and the diffusion headline, on ONE ground truth
(prim_decoder's test GT: seed-2 2,048-point subsample), so `paired_boot.py` can compare them object by object.

Boxes: saved tokens prim_k{K}_s{seed}.npz -> render_eval (same seed as prim_decoder) -> CD to GT; the 3 training
seeds play the role of samples. Diffusion: pred_test_k5_s100_cf_lft.npz, subsampled exactly as prim_decoder.score.
Writes <out>/D_pred_test_k5_s100_<name>.npz (D, cats, obj) and prints mean rank (check vs prim_decoder.json).

python scripts/box_boot.py --prim ~/3deeg-runs/prim_eeg --headline <pred_test_k5_s100_cf_lft.npz> --out ~/3deeg-runs/dboot/prim
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from n3d import config
from n3d.identify import cd_matrix
from scripts.prim_decoder import NPT, load_objects, render_eval


def dmat(P, Gt, dev):
    if P.shape[1] != NPT:
        P = P[:, np.random.default_rng(1).choice(P.shape[1], NPT, replace=False)]
    return cd_matrix(torch.from_numpy(np.ascontiguousarray(P)).float().to(dev), Gt).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prim", required=True)
    ap.add_argument("--headline", required=True)
    ap.add_argument("--K", nargs="+", type=int, default=[2, 3, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    pts, _, obj_cat, sp = load_objects(config.default_data_root())
    te = sp["test"]
    G = pts[te][:, np.random.default_rng(2).choice(pts.shape[1], NPT, replace=False)]
    Gt, cats = torch.from_numpy(G).to(dev), obj_cat[te]
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    def save(name, Ds):
        D = np.stack(Ds).astype(np.float32)
        own = D[:, np.arange(len(te)), np.arange(len(te))]
        print(name, "mean rank", round(float(((D < own[:, :, None]).sum(2) + 1).mean()), 2), flush=True)
        np.savez_compressed(out / f"D_pred_test_k5_s100_{name}.npz", D=D, cats=cats, obj=te)

    for K in a.K:
        Ds = []
        for s in a.seeds:
            z = np.load(Path(a.prim).expanduser() / f"prim_k{K}_s{s}.npz")
            assert (z["obj"] == te).all()
            Ds.append(dmat(render_eval(z["tokens"]), Gt, dev))
        save(f"box_k{K}", Ds)
    z = np.load(Path(a.headline).expanduser())
    assert (z["obj"] == te).all()
    save("headline_primG", [dmat(z["pred"][:, s], Gt, dev) for s in range(z["pred"].shape[1])])


if __name__ == "__main__":
    main()
