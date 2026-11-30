"""Which channel order fits the data? Spatial-smoothness test of candidate montages.

Volume conduction makes nearby electrodes correlate. For each person (training trials only): the 64x64 correlation of
the raw channel signals (video epochs, concatenated over trials), and of the evoked response (static-image trial
mean). For each candidate order, 3D positions from MNE standard_1005; score = Spearman rho between pairwise electrode
distance and pairwise signal correlation over all 2016 pairs (true order: clearly negative). Null: 1,000 random
relabellings of the channels (positions permuted). Reported with and without pairs at r > 0.99 (interpolated channels).
Channels that are constant within (almost) every trial (the reference: index 9) are reported and excluded; per-trial
offsets are removed before correlating.

Proxies (not in standard_1005): CB1/CB2 -> I1/I2 (cerebellar sites, inion level). actiCAP FT9/FT10, TP9/TP10, PO9/PO10
are in standard_1005. Near-reference check: Spearman between each channel's variance and its distance to FZ.

python scripts/montage_test.py --out ~/3deeg-runs/montage_test
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy.stats import rankdata, spearmanr

from n3d.data import load_bundle, make_splits
from scripts.ocular_control import ACTICAP, NEUROSCAN

PROXY = {"CB1": "I1", "CB2": "I2"}


def positions(names):
    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    up = {k.upper(): v for k, v in pos.items()}
    return np.array([up[PROXY.get(n.upper(), n.upper())] for n in names])


def score(C, P, rng, n_perm, drop_interp, ch):
    C, P = C[np.ix_(ch, ch)], P[ch]
    n = len(ch); iu = np.triu_indices(n, 1)
    c = C[iu]
    keep = np.abs(c) <= 0.99 if drop_interp else np.ones_like(c, bool)
    rc = rankdata(c[keep]); rc = (rc - rc.mean()) / rc.std()
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)

    def rho(Dm):
        rd = rankdata(Dm[iu][keep]); rd = (rd - rd.mean()) / rd.std()
        return float((rc * rd).mean())

    r = rho(D)
    null = np.array([rho(D[np.ix_(p, p)]) for p in (rng.permutation(n) for _ in range(n_perm))])
    return {"rho": r, "null_mean": float(null.mean()), "null_sd": float(null.std()), "z": float((r - null.mean()) / null.std()),
            "pct_null_below": float((null < r).mean() * 100), "beats_all": bool((null > r).all()), "n_pairs": int(keep.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    orders = {"neuroscan": positions(NEUROSCAN), "acticap": positions(ACTICAP)}
    fz = NEUROSCAN.index("FZ")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"proxy": PROXY, "subjects": {}}
    for s in a.participants:
        b = load_bundle(None, (s,))
        tr = make_splits(b, "ours")["train"]
        m = np.isin(b.trial_obj, tr)
        wsd = b.dyn[m].astype(np.float32).std(2)  # (trials, 64) within-trial sd
        flat = np.flatnonzero((wsd < 1e-6).mean(0) > 0.99)  # channels constant within (almost) every trial
        X = b.dyn[m].astype(np.float32)
        X = (X - X.mean(2, keepdims=True)).transpose(1, 0, 2).reshape(64, -1)  # per-trial offsets removed
        ch = np.array([i for i in range(64) if i not in flat])
        C_raw = np.corrcoef(X)
        var = X.var(1)
        E = b.stat[m].astype(np.float64).mean(0)
        C_evk = np.full((64, 64), np.nan); C_evk[np.ix_(ch, ch)] = np.corrcoef(E[ch])
        iu = np.triu_indices(len(ch), 1)
        n_interp = int((np.abs(C_raw[np.ix_(ch, ch)][iu]) > 0.99).sum())
        nb = [i for i in ch if np.linalg.norm(orders["neuroscan"][i] - orders["neuroscan"][fz]) > 0]
        r = {"n_trials": int(m.sum()), "flat_channels_idx": [int(i) for i in flat],
             "flat_channels_neuroscan": [NEUROSCAN[i] for i in flat], "flat_channels_acticap": [ACTICAP[i] for i in flat],
             "n_pairs_r_gt_099": n_interp, "lowest_var_nonflat": [NEUROSCAN[i] for i in ch[np.argsort(var[ch])[:4]]],
             "var_vs_dist_to_FZ_rho": float(spearmanr(var[nb], np.linalg.norm(orders["neuroscan"][nb] - orders["neuroscan"][fz], axis=1)).statistic)}
        for sig, C in (("raw", C_raw), ("evoked", C_evk)):
            for drop in (False, True):
                for o, P in orders.items():
                    r[f"{sig}{'_drop' if drop else ''}_{o}"] = score(C, P, np.random.default_rng(0), a.n_perm, drop, ch)
        res["subjects"][s] = r
        print(s, "flat", r["flat_channels_neuroscan"], "/", r["flat_channels_acticap"], f"interp pairs {n_interp}", "| raw rho ns {:.3f} (z {:.1f}) ac {:.3f} (z {:.1f}) | evoked ns {:.3f} ac {:.3f} | var~dFZ {:.2f}".format(
            r["raw_neuroscan"]["rho"], r["raw_neuroscan"]["z"], r["raw_acticap"]["rho"], r["raw_acticap"]["z"],
            r["evoked_neuroscan"]["rho"], r["evoked_acticap"]["rho"], r["var_vs_dist_to_FZ_rho"]), flush=True)
        json.dump(res, open(out / "montage_test.json", "w"), indent=1)
        del b, X
    keys = [k for k in next(iter(res["subjects"].values())) if isinstance(next(iter(res["subjects"].values()))[k], dict)]
    S = res["subjects"].values()
    res["summary"] = {k: {"median_rho": float(np.median([v[k]["rho"] for v in S])), "median_z": float(np.median([v[k]["z"] for v in S])),
                          "n_beats_all": int(sum(v[k]["beats_all"] for v in S)), "n": len(S)} for k in keys}
    res["summary"]["var_vs_dist_to_FZ_median_rho"] = float(np.median([v["var_vs_dist_to_FZ_rho"] for v in S]))
    json.dump(res, open(out / "montage_test.json", "w"), indent=1)
    for k, v in res["summary"].items():
        print(k, v)


if __name__ == "__main__":
    main()
