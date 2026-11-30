"""Eye-movement / ocular-artifact control for CLIP decoding.

The released EEG carries no channel names, the paper reports no ICA/EOG correction, and the rotating-object videos were
free-viewed (fixation cross only between blocks). Object-specific gaze paths could therefore drive decoding through
ocular artifacts at the front of the head. This script asks whether decoding lives where vision lives (occipital) or
where the eyes are (frontopolar / horizontal-EOG derivations).

1. Montage check. Channel order (--montage): Neuroscan Quik-Cap 64 (NEUROSCAN, default; from the first author's
   chan_order_ori, gzq17/neuro-3D issue #2) or the earlier actiCAP-64 guess (ACTICAP). Tested on the data, training
   trials only: blink-like peak-to-peak amplitude should rank Fp/AF channels highest, the early visual evoked
   response (static trial mean at the global-field-power peak) should rank O/PO channels highest. Data-driven groups
   (top-8 by each index) are reported as a montage-free backup.
2. Decode CLIP from channel subsets with the late-fusion readout of scripts/late_fusion.py (per-person ridge, object
   averages, weights from training CV only, 3 streams), per stream and fused, test 2AFC, n nulls per subset
   (shuffled training targets, one shuffle shared by all decoders).
   eog4 = four virtual EOG derivations (neuroscan: VEOG (FP1+FPZ+FP2)/3, HEOG F7-F8, FT7-FT8, FP1-FP2).
   post_reg = posterior channels after regressing the eog4 signals out (coefficients fit per person on training trials).

python scripts/ocular_control.py --out ~/3deeg-runs/ocular
"""
import argparse
import json
from pathlib import Path

import numpy as np

from n3d.attr_probe import _avg, _zscore_per_sub, binned, load, pair_2afc
from scripts.weighted_grand import cv_2afc, fit_eval

ACTICAP = ("Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 "
           "PO10 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FT9 FT7 FC3 FC4 FT8 FT10 C5 C1 C2 C6 TP7 CP3 CPz CP4 TP8 P5 P1 P2 P6 PO7 "
           "PO3 POz PO4 PO8").split()  # first guess (2026-11-22); superseded by NEUROSCAN
# Neuroscan Quik-Cap 64 order, from the first author (gzq17/neuro-3D issue #2, chan_order_ori; preprocessing at commit
# a21e6bf reads .cnt and re-references to FZ). Data check: FZ/FCZ/CZ lowest variance, neighbour correlations high,
# blink peaks at FP*/mastoids, VEP peaks parieto-occipital. Not confirmed by the authors for the released arrays.
NEUROSCAN = ("FP1 FPZ FP2 AF3 AF4 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8 T7 C5 C3 C1 CZ C2 C4 C6 "
             "T8 M1 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 M2 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO5 PO3 POZ PO4 PO6 PO8 CB1 O1 "
             "OZ O2 CB2").split()
MONTAGES = {
    "neuroscan": dict(names=NEUROSCAN, front=["FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8", "F5", "F6"],
                      occ=["O1", "OZ", "O2", "PO7", "PO3", "POZ", "PO4", "PO8"],
                      eog=[(["FP1", "FPZ", "FP2"], []), (["F7"], ["F8"]), (["FT7"], ["FT8"]), (["FP1"], ["FP2"])]),
    "acticap": dict(names=ACTICAP, front=["Fp1", "Fp2", "AF7", "AF3", "AF4", "AF8", "F7", "F8"],
                    occ=["O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8"],
                    eog=[(["Fp1", "Fp2"], []), (["F7"], ["F8"]), (["AF7"], ["AF8"]), (["FT9"], ["FT10"])]),
}
MT = MONTAGES["neuroscan"]  # set in main()
IX = {}


def set_montage(name):
    global MT, IX, FRONT8, OCC8, POST, ACTIVE
    MT = MONTAGES[name]; ACTIVE = MT["names"]
    IX = {n: i for i, n in enumerate(ACTIVE)}
    FRONT8, OCC8 = MT["front"], MT["occ"]
    POST = [n for n in ACTIVE if n.upper().startswith(("CP", "P", "O", "TP", "CB")) and not n.upper().startswith("FP")]


set_montage("neuroscan")


def eog(x):  # (n, 64, t) -> (n, 4, t) virtual EOG derivations (montage-specific, see MONTAGES)
    c = lambda ns: sum(x[:, IX[n]] for n in ns) / len(ns)
    return np.stack([c(p) - (c(m) if m else 0) for p, m in MT["eog"]], 1)


def regress_out(x, e, fit_mask, ch):
    """x[:, ch] minus its least-squares projection on e (coefficients fit on fit_mask trials, all time points)."""
    xs = x[:, ch]
    E = e[fit_mask].transpose(0, 2, 1).reshape(-1, e.shape[1]).astype(np.float64)
    Xf = xs[fit_mask].transpose(0, 2, 1).reshape(-1, len(ch)).astype(np.float64)
    B = np.linalg.lstsq(E, Xf, rcond=None)[0]  # (4, len(ch))
    return (xs - np.einsum("nkt,kc->nct", e, B)).astype(np.float32)


def streams(stat, dyn):
    return {"stat": binned(stat[:, :, 75:125], 5), "dynwin": binned(dyn[:, :, 25:125], 5),
            "full": np.concatenate([binned(dyn, 20), binned(stat, 10)], 1)}


def montage_check(b, trmask):
    idx = np.flatnonzero(trmask)
    chunks = [idx[i:i + 1000] for i in range(0, len(idx), 1000)]  # avoid copying the whole training set at once
    p2p = np.median(np.concatenate([np.ptp(b.dyn[c], axis=2) for c in chunks]), 0)  # blinks: largest frontopolar
    erp = sum(b.stat[c].sum(0) for c in chunks) / len(idx)  # (64, t)
    gfp = erp.std(0)
    tpk = int(np.argmax(gfp[: int(0.6 * len(gfp))]))
    vep = np.abs(erp[:, tpk])
    top = lambda v: [ACTIVE[i] for i in np.argsort(-v)[:8]]
    return {"blink_top8": top(p2p), "vep_top8": top(vep), "gfp_peak_sample": tpk,
            "blink_top8_idx": [int(i) for i in np.argsort(-p2p)[:8]], "vep_top8_idx": [int(i) for i in np.argsort(-vep)[:8]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", nargs="+", default=[f"sub{i:02d}" for i in range(1, 13)])
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--subsets", nargs="+", default=["occ8", "front8", "eog4", "post", "post_reg", "blink_dd8", "vep_dd8", "all"])
    ap.add_argument("--export", action="store_true", help="save fused test readouts <out>/oc_<subset>[_perm{k}].npz for clipfile")
    ap.add_argument("--montage", default="neuroscan", choices=list(MONTAGES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_montage(a.montage)
    b, splits, T = load(a.participants)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    Y = T["clip"]
    subs = np.unique(b.trial_sub)
    trmask = np.isin(b.trial_obj, tr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"montage_order": a.montage, "montage": montage_check(b, trmask), "subsets": {}, "post": POST}
    print("montage", json.dumps(res["montage"]), flush=True)
    js = out / ("ocular_export.json" if a.export else "ocular_control.json")
    json.dump(res, open(js, "w"), indent=1)
    zz = lambda P: (P - P.mean(0)) / (P - P.mean(0)).std()

    def subset(name):
        if name == "all":
            return b.stat, b.dyn
        if name == "eog4":
            return eog(b.stat), eog(b.dyn)
        if name == "post_reg":
            ch = [IX[n] for n in POST]
            st, dy = np.empty((len(b.stat), len(ch), b.stat.shape[2]), np.float32), np.empty((len(b.dyn), len(ch), b.dyn.shape[2]), np.float32)
            for s in subs:  # per person: fit on that person's training trials
                m = b.trial_sub == s
                st[m] = regress_out(b.stat[m], eog(b.stat[m]), trmask[m], ch)
                dy[m] = regress_out(b.dyn[m], eog(b.dyn[m]), trmask[m], ch)
            return st, dy
        ch = {"front8": [IX[n] for n in FRONT8], "occ8": [IX[n] for n in OCC8], "post": [IX[n] for n in POST],
              "blink_dd8": res["montage"]["blink_top8_idx"], "vep_dd8": res["montage"]["vep_top8_idx"]}[name]
        return b.stat[:, ch], b.dyn[:, ch]

    ybar, sd = Y[tr].mean(0), (Y[tr] - Y[tr].mean(0)).std()
    for name in a.subsets:
        st, dy = subset(name)
        A, w = {}, {}
        for k, F in streams(st, dy).items():
            F = _zscore_per_sub(F.astype(np.float32), b, tr)
            for s in subs:
                A[k, s] = {sp: _avg(F, b.trial_obj, splits[sp], b.trial_sub == s) for sp in ("train", "val", "test")}
                w[k, s] = max(cv_2afc(A[k, s]["train"], Y[tr]) - 0.5, 0.0)
        del st, dy

        def fuse(Ytr, tag=None):
            per, tot = {}, {}
            for (k, s), wi in w.items():
                if wi > 0:
                    pt = fit_eval(A[k, s]["train"], Ytr, A[k, s]["val"], Y[va], A[k, s]["test"])[3]
                    per[k] = per.get(k, 0) + wi * zz(pt); tot[k] = tot.get(k, 0) + wi
            sc = {k: pair_2afc(per[k] / tot[k], Y[te], cat=b.obj_cat[te]) for k in per}
            fused = sum(per.values()) / sum(tot.values())
            if a.export and tag:
                Z = fused - fused.mean(0)
                np.savez(out / f"{tag}.npz", clip=(ybar + Z / Z.std() * sd).astype(np.float32), obj=te)
            sc["fused"] = pair_2afc(fused, Y[te], cat=b.obj_cat[te])
            return {k: {m: float(v[m]) for m in v if np.isscalar(v[m])} for k, v in sc.items()}

        r = {"real": fuse(Y[tr], f"oc_{name}"), "null": [], "n_weighted": int(sum(v > 0 for v in w.values()))}
        nperm = 0 if name == "all" and not a.export else a.n_perm
        for p in range(nperm):
            r["null"].append(fuse(Y[np.random.default_rng(p).permutation(tr)], f"oc_{name}_perm{p}"))
        res["subsets"][name] = r
        line = " ".join(f"{k} {v['2afc']:.3f}" for k, v in r["real"].items())
        if r["null"]:
            nf = [n["fused"]["2afc"] for n in r["null"]]
            line += f" | null fused {np.mean(nf):.3f}+-{np.std(nf):.3f}"
        print(name, line, flush=True)
        json.dump(res, open(js, "w"), indent=1)


if __name__ == "__main__":
    main()
