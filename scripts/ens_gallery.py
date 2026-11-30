"""Gallery for EEG-driven generation: rank of each generated cloud's own object among all 144 test objects
(Chamfer, mean over samples), real vs null histograms, and example rows (true object | EEG-generated | sibling).

python scripts/ens_gallery.py --pred ~/3deeg-runs/ens12/pred_test_k5_s100_cf_ens.npz --out figs/gen_ensemble_12.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from n3d.data import load_bundle
from n3d.figs import _panel


def cd_matrix(pred, gt, n=1024, seed=0):
    rng = np.random.default_rng(seed)
    g = torch.tensor(gt[:, rng.choice(gt.shape[1], n, replace=False)])
    out = np.zeros((pred.shape[0], gt.shape[0]))
    for s in range(pred.shape[1]):
        p = torch.tensor(pred[:, s][:, rng.choice(pred.shape[2], n, replace=False)])
        for i in range(len(p)):
            d = torch.cdist(p[i:i + 1].expand(len(g), -1, -1), g) ** 2
            out[i] += (d.amin(2).mean(1) + d.amin(1).mean(1)).numpy()
    return out / pred.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--null-ranks", default=None, help="json list of per-null mean ranks (optional, for the histogram)")
    ap.add_argument("--out", default="figs/gen_ensemble_12.png")
    ap.add_argument("--rows", type=int, default=6)
    a = ap.parse_args()
    d = np.load(a.pred)
    pred, gt, obj = d["pred"], d["gt"], d["obj"]
    b = load_bundle(None, ("sub01",))
    cat = b.obj_cat[obj]
    C = cd_matrix(pred.astype(np.float32), gt.astype(np.float32))
    rank = (C < np.diag(C)[:, None]).sum(1) + 1  # 1 = own object nearest
    sib = np.array([[j for j in range(len(obj)) if cat[j] == cat[i] and j != i][0] for i in range(len(obj))])
    win_sib = np.diag(C) < C[np.arange(len(obj)), sib]
    cache = Path(a.out).with_suffix(".json")
    cache.write_text(json.dumps({"rank": rank.tolist(), "win_sibling": win_sib.tolist(), "obj": obj.tolist()}))
    print(f"mean rank {rank.mean():.1f}  top-5 {(rank <= 5).mean():.3f}  beats sibling {win_sib.mean():.3f}")

    order = [i for i in np.argsort(rank) if win_sib[i]][:a.rows]
    fig = plt.figure(figsize=(9, 2.6 * a.rows + 2.6))
    ax0 = fig.add_subplot(a.rows + 1, 1, 1)
    ax0.hist(rank, bins=np.arange(0, 150, 6), color="#3b6ea5", alpha=.85, label="EEG-generated")
    ax0.axhline(len(rank) / 24, color="k", ls="--", lw=1, label="chance (uniform)")
    ax0.set_xlabel("rank of the true object among 144 test objects (1 = nearest)")
    ax0.set_ylabel("objects"); ax0.legend(fontsize=8)
    ax0.set_title(f"mean rank {rank.mean():.1f} (chance 72.5), top-5 {(rank <= 5).mean():.1%} (chance 3.5%)", fontsize=9)
    for r, i in enumerate(order):
        name = b.objects[obj[i]]
        for c, (pts, t) in enumerate([(gt[i], f"seen: {name}"), (pred[i, 0], f"generated from EEG (rank {rank[i]})"),
                                       (gt[sib[i]], f"sibling: {b.objects[obj[sib[i]]]}")]):
            ax = fig.add_subplot(a.rows + 1, 3, 3 * (r + 1) + c + 1, projection="3d")
            _panel(ax, pts, t)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
