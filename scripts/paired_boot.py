"""Paired bootstrap over test objects for the 3D identification metrics.

Inputs: D_<stem>.npz written by `n3d.identify --save-d` (D: (samples, N, N) Chamfer from generated cloud of object i
to every GT; same subsampling seed as the reported numbers, so mean rank / top-5 reproduce them exactly).
Per object, averaged over the samples: rank, top-5 hit, own CD (D[i, i]), and exhaustive within-category 2AFC (share
of same-category siblings farther than the true object; deterministic, so it differs slightly from the reported
one-random-sibling version). Resample the 144 objects with replacement (gallery fixed), same resample for every
condition, so differences are paired. Reports 95% percentile CIs and a two-sided bootstrap p for each difference.

Captures object-sampling variance only, not decoder-seed variance; the seed-0 vs seed-1 pair is reported as a guide
to that.

python scripts/paired_boot.py --root ~/3deeg-runs/dboot --out ~/3deeg-runs/dboot/paired_boot.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

COND = {  # name -> (run, file tag)
    "headline": ("bench_clip_pn_film_s0", "_cf_lft"),
    "true_clip": ("bench_clip_pn_film_s0", ""),
    "film_s1": ("bench_clip_pn_film_s1", "_cf_lft"),
    "concat_s0": ("bench_clip_pn_concat_s0", "_cf_lft"),
    "concat_s1": ("bench_clip_pn_concat_s1", "_cf_lft"),
    "kernel": ("bench_clip_pn_film_s0", "_cf_lfk"),
    "trial_avg_lf": ("bench_clip_pn_film_s0", "_cf_lf"),
    "ensemble": ("bench_clip_pn_film_s0", "_cf_ens"),
    "ocular_all": ("bench_clip_pn_film_s0", "_cf_oc_all"),
    "ocular_post_reg": ("bench_clip_pn_film_s0", "_cf_oc_post_reg"),
    "new_person": ("bench_clip_pn_film_s0", "_cf_ns"),
    "geo_both": ("geo_clip_pn_film_s0", "_cf_gd_eeg"),
    "drop_both": ("geo_drop_pn_film_s0", "_cf_gd_eeg"),
    "drop_clip_only": ("geo_drop_pn_film_s0", "_cf_gd_eegclip_zerogeo"),
    "drop_code_only": ("geo_drop_pn_film_s0", "_cf_gd_zeroclip_eeggeo"),
    "drop_trueclip_only": ("geo_drop_pn_film_s0", "_cf_gd_trueclip_zerogeo"),
    # Step-B boxes vs the diffusion headline on prim_decoder's GT subsample (scripts/box_boot.py); box "samples" = seeds
    "headline_primG": ("prim", "_headline_primG"),
    "box_k2": ("prim", "_box_k2"),
    "box_k3": ("prim", "_box_k3"),
    "box_k8": ("prim", "_box_k8"),
}
BOX = ("headline_primG", "box_k2", "box_k3", "box_k8")
PAIRS = [("headline", c) for c in COND if c not in ("headline", "true_clip", "drop_trueclip_only") + BOX] + [
    ("headline_primG", "box_k2"), ("headline_primG", "box_k3"), ("headline_primG", "box_k8"), ("box_k3", "box_k2"), ("box_k3", "box_k8"),
    ("film_s1", "concat_s1"), ("ocular_all", "ocular_post_reg"), ("drop_clip_only", "drop_both"),
    ("drop_code_only", "drop_both"), ("drop_clip_only", "drop_code_only")]


def per_object(D, cats):
    K, N, _ = D.shape
    own = D[:, np.arange(N), np.arange(N)]  # (K, N)
    rank = (D < own[:, :, None]).sum(2) + 1
    within = np.full((K, N), np.nan)
    for i in range(N):
        sib = np.flatnonzero((cats == cats[i]) & (np.arange(N) != i))
        if len(sib):
            within[:, i] = (D[:, i, sib] > own[:, i, None]).mean(1)
    return {"rank": rank.mean(0), "top5": (rank <= 5).mean(0), "cd": own.mean(0), "within": within.mean(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    obj, cats, M = None, None, {}
    for name, (run, tag) in COND.items():
        f = root / run / f"D_pred_test_k5_s100{tag}.npz"
        if not f.exists():
            print("missing", name, f); continue
        z = np.load(f)
        if obj is None:
            obj, cats = z["obj"], z["cats"]
        assert (z["obj"] == obj).all()
        M[name] = per_object(z["D"], cats)
    N = len(obj)
    idx = np.random.default_rng(0).integers(0, N, (a.n_boot, N))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    res = {"n_objects": int(N), "n_boot": a.n_boot, "conditions": {}, "pairs": {}}
    for name, m in M.items():
        res["conditions"][name] = {k: {"mean": float(np.nanmean(v)), "ci95": ci(np.nanmean(v[idx], 1))} for k, v in m.items()}
    for x, y in PAIRS:
        if x not in M or y not in M:
            continue
        r = {}
        for k in ("rank", "top5", "cd", "within"):
            d = M[y][k] - M[x][k]
            bd = np.nanmean(d[idx], 1)
            p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
            r[k] = {"diff": float(np.nanmean(d)), "ci95": ci(bd), "p_boot": float(min(1.0, max(p, 1 / a.n_boot)))}
        res["pairs"][f"{y} - {x}"] = r
    Path(a.out).expanduser().write_text(json.dumps(res, indent=1))
    for name, c in res["conditions"].items():
        print(f"{name:20s} rank {c['rank']['mean']:5.1f} [{c['rank']['ci95'][0]:.1f}, {c['rank']['ci95'][1]:.1f}]  "
              f"top5 {c['top5']['mean']:.3f}  cd {c['cd']['mean']:.4f}  within {c['within']['mean']:.3f}")
    for name, r in res["pairs"].items():
        print(f"{name:36s} d_rank {r['rank']['diff']:+5.1f} [{r['rank']['ci95'][0]:+.1f}, {r['rank']['ci95'][1]:+.1f}] "
              f"p {r['rank']['p_boot']:.4f} | d_top5 {r['top5']['diff']:+.3f} p {r['top5']['p_boot']:.4f}")


if __name__ == "__main__":
    main()
