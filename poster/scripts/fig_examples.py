"""Poster figure: true shape vs EEG -> diffusion vs EEG -> 3 boxes, for test objects picked by a fixed rule.

Read-only plotting of saved outputs (no training, no new experiments):
  ~/3deeg-runs/lf3t/pred_test_k5_s100_cf_lft.npz   headline single-trial late-fusion readout -> concat diffusion
                                                   (SYMPOSIUM_RESULTS.md L391: rank 40.2, top-5 0.165, CD 0.0651)
  ~/3deeg-runs/prim_eeg/prim_k3_s0.npz             same readout -> 3 oriented boxes, seed 0 (L849 reports 3-seed mean)
  ~/3deeg-data/neuro-3d/packed/                    true point clouds + object names

Selection rule (stated on the poster): rank each object's EEG-generated cloud (sample 0) among all 144 true test
shapes by Chamfer distance (1024-point subsamples), then show the objects at fixed percentiles of that rank.
The per-object ranks here are only used to pick and order examples; they are not reported as results.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import cKDTree

RUNS = Path.home() / "3deeg-runs"
DATA = Path.home() / "3deeg-data/neuro-3d/packed"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "poster/figs")
OUT.mkdir(parents=True, exist_ok=True)
NAVY = "#25344F"


def pc_norm(x):
    x = x - x.mean(0, keepdims=True)
    return x / np.sqrt((x ** 2).sum(1)).max()


def rot6d(x):
    a1, a2 = x[:3], x[3:6]
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - (b1 @ a2) * b1
    b2 /= np.linalg.norm(b2)
    return np.stack([b1, b2, np.cross(b1, b2)], -1)


def chamfer(a, b):
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return (da ** 2).mean() + (db ** 2).mean()


def sub(x, n, seed=0):
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


meta = json.loads((DATA / "objects.json").read_text())
names = meta["objects"]
geo = np.load(DATA / "geometry_point_cloud_simple.npy", mmap_mode="r")

d = np.load(RUNS / "lf3t/pred_test_k5_s100_cf_lft.npz")
obj, pred, gt = d["obj"], d["pred"][:, 0], d["gt"]
b = np.load(RUNS / "prim_eeg/prim_k3_s0.npz")
assert (b["obj"] == obj).all()
boxes = b["tokens"]

# rank of own object among 144 (pick rule only)
n = len(obj)
G = [sub(gt[i], 1024, 1) for i in range(n)]
ranks = np.zeros(n, int)
for i in range(n):
    p = sub(pred[i], 1024, 2)
    cds = np.array([chamfer(p, G[j]) for j in range(n)])
    ranks[i] = 1 + (cds < cds[i]).sum()
order = np.argsort(ranks, kind="stable")
pcts = [5, 25, 50, 75, 90]
picks = [order[int(round(q / 100 * (n - 1)))] for q in pcts]
print("mean rank (sample 0, 1024 pts, pick rule only):", ranks.mean())
for q, i in zip(pcts, picks):
    print(q, names[obj[i]], ranks[i])


def box_faces(t):
    c, h, R = t[:3], np.exp(t[3:6]), rot6d(t[6:12])
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    v = c + (s * h) @ R.T
    F = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [[v[k] for k in f] for f in F]


def swap(p):  # data is y-up; matplotlib is z-up
    p = np.asarray(p)
    return p[..., [0, 2, 1]]


def setup(ax):
    ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.75, 0.75); ax.set_zlim(-0.75, 0.75)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-60)
    ax.set_axis_off()


def scatter(ax, p, color):
    p = swap(sub(p, 2500, 3))
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.6, c=color, alpha=0.75, linewidths=0, depthshade=True)


rows = ["true\nobject", "EEG \u2192\ndiffusion", "EEG \u2192\n3 boxes"]
cols = len(picks)
fig = plt.figure(figsize=(13.6, 7.9), dpi=200)
gs = fig.add_gridspec(3, cols + 1, width_ratios=[0.78] + [1] * cols, wspace=0.0, hspace=0.02,
                      left=0.0, right=1.0, top=0.88, bottom=0.0)
cmap = ["#4d4d4d", "#2b6cb0", "#c05621"]
for r, label in enumerate(rows):
    axl = fig.add_subplot(gs[r, 0]); axl.set_axis_off()
    axl.text(0.92, 0.5, label, ha="right", multialignment="right", va="center", fontsize=23, color=NAVY, fontweight="bold")
for c, i in enumerate(picks):
    cat = names[obj[i]].split("_", 1)[1].rsplit("_", 1)[0].replace("_", " ")
    for r in range(3):
        ax = fig.add_subplot(gs[r, c + 1], projection="3d"); setup(ax)
        if r == 0:
            scatter(ax, pc_norm(np.asarray(geo[obj[i]][:, :3], np.float64)), cmap[0])
            ax.set_title(f"{cat}\n{pcts[c]}th pct.", fontsize=22, color=NAVY, pad=-2)
        elif r == 1:
            scatter(ax, pred[i], cmap[1])
        else:
            for t, (fc, ec) in zip(boxes[i], [("#f6ad55", "#9c4221"), ("#68d391", "#22543d"), ("#b794f4", "#44337a")]):
                pc = Poly3DCollection([[swap(v) for v in f] for f in box_faces(t)],
                                      facecolor=fc, edgecolor=ec, linewidths=1.1, alpha=0.38)
                ax.add_collection3d(pc)
fig.savefig(OUT / "examples_diffusion_boxes.png", dpi=200, facecolor="white")
np.savez(OUT / "examples_pick.npz", obj=obj, ranks=ranks, picks=np.array(picks), pcts=np.array(pcts))
print("saved", OUT / "examples_diffusion_boxes.png")
