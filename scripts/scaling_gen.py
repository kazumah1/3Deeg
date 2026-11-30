"""EEG -> 3D as a function of the number of participants: fuse the saved per-person bank predictions
(late_fusion.py --bank, object averages: ~/3deeg-runs/lf3/bank_preds.npz; 20 streams x 12 people, test preds and
train-CV reliability weights) over random subsets of n people, rescale to the training CLIP spread and export
<out>/sc{n}_{d}.npz for modal_n3d.py::clipfile. Also prints CLIP 2AFC per subset.

python scripts/scaling_gen.py --out ~/3deeg-runs/scgen
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import load, pair_2afc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=str(Path("~/3deeg-runs/lf3/bank_preds.npz").expanduser()))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3, 6, 9, 12])
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b, splits, T = load([f"sub{i:02d}" for i in range(1, 13)])
    tr, te = splits["train"], splits["test"]
    Y = T["clip"]
    z = np.load(a.bank, allow_pickle=True)
    keys, pt, w = [str(k) for k in z["keys"]], z["pt"], z["w"]
    person = np.array([k.split("|")[-1] for k in keys])
    people = sorted(set(person))
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()
    ybar, sd = Y[tr].mean(0), (Y[tr] - Y[tr].mean(0)).std()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for n in a.sizes:
        for d in range(1 if n == len(people) else a.draws):
            sel = np.random.default_rng(1000 * n + d).choice(people, n, replace=False)
            m = np.isin(person, sel) & (w > 0)
            P = sum(w[i] * zz(pt[i]) for i in np.where(m)[0]) / w[m].sum()
            Z = P - P.mean(0)
            np.savez(out / f"sc{n}_{d}.npz", clip=(ybar + Z / Z.std() * sd).astype(np.float32), obj=te)
            res[f"sc{n}_{d}"] = {"people": list(map(str, sel)), "clip_2afc": pair_2afc(P, Y[te])["2afc"]}
            print(f"sc{n}_{d}", sel, round(res[f"sc{n}_{d}"]["clip_2afc"], 3), flush=True)
    json.dump(res, open(out / "scaling_gen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
