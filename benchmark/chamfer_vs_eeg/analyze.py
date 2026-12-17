"""Does a lower shape error mean a decoder uses the EEG more?

Every decoder here was run twice on the same 144 test objects: with its real EEG readout, and with readouts
trained on shuffled labels (5 or more draws). Shuffled readouts carry no information about the object, so a
metric that measures EEG use should put every real decoder ahead of every shuffled one, across decoders.

    python benchmark/chamfer_vs_eeg/analyze.py RUNS --out benchmark/chamfer_vs_eeg/results

RUNS holds eval_test_k5_s100*.json (Chamfer per object) and identify_pred_test_k5_s100*.json (each generated
cloud ranked against all 144 test objects). No point clouds or models are needed.

All decoders and objects were examined before, so this is a retrospective comparison of metrics.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

MIN_NULLS = 5
# metric: (source, key, +1 if higher is better)
METRICS = {
    "mean Chamfer": ("eval", "cd", -1),
    "best-of-5 Chamfer": ("eval", "cd_best", -1),
    "F-score @0.02": ("eval", "f@0.02", 1),
    "rank of own object": ("id", "mean_rank", -1),
    "across-category 2AFC": ("id", "afc_across_cat", 1),
    "within-category 2AFC": ("id", "afc_within_cat", 1),
}


def read(f):
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError:
        return None


def load(f):
    """Metric values for one run, and Chamfer per object; None if unusable."""
    e, i = read(f), None
    g = f.with_name(f.name.replace("eval_test", "identify_pred_test", 1))
    if g.exists():
        i = read(g)
    if not e or not i or "rows" not in e or e["summary"].get("n_objects") != 144:
        return None
    cd, fs = {}, {}
    for r in e["rows"]:
        cd.setdefault(r["obj"], []).append(r["cd"])
        fs.setdefault(r["obj"], []).append(r["f@0.02"])
    if {len(v) for v in cd.values()} != {5}:
        return None
    obj = sorted(cd)
    per = np.array([np.mean(cd[o]) for o in obj])
    vals = {"cd": per.mean(), "cd_best": np.mean([min(cd[o]) for o in obj]), "f@0.02": np.mean([np.mean(fs[o]) for o in obj])}
    return {"obj": obj, "cd": per, "m": {k: float((vals if s == "eval" else i)[key]) for k, (s, key, _) in METRICS.items()}}


def collect(root):
    runs, skipped = {}, []
    for f in sorted(root.rglob("eval_test_k5_s100*.json")):
        rel = str(f.relative_to(root))
        m = re.search(r"_perm(\d+)", rel)
        r = load(f)
        if r is None:
            skipped.append(rel)
            continue
        runs.setdefault(re.sub(r"_perm\d+", "", rel), {"real": None, "null": []})
        if m:
            runs[re.sub(r"_perm\d+", "", rel)]["null"].append(r)
        else:
            runs[rel]["real"] = r
    keep = {k: v for k, v in runs.items() if v["real"] and len(v["null"]) >= MIN_NULLS}
    return keep, skipped


def spearman(x, y):
    rank = lambda v: np.array([np.mean(np.flatnonzero(np.sort(v) == a)) for a in v])
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default=r"^(symposium|smoke)/", help="duplicates and smoke tests")
    a = ap.parse_args()
    runs, skipped = collect(a.runs)
    runs = {k: v for k, v in runs.items() if not re.search(a.exclude, k)}
    names = sorted(runs, key=lambda k: runs[k]["real"]["m"]["mean Chamfer"])
    sign = {k: s for k, (_, _, s) in METRICS.items()}
    real = {k: {n: runs[n]["real"]["m"][k] for n in names} for k in METRICS}
    null = {k: {n: float(np.mean([r["m"][k] for r in runs[n]["null"]])) for n in names} for k in METRICS}

    lines = [f"{len(names)} decoders with at least {MIN_NULLS} shuffled-label draws.\n",
             "| metric | real beats its own shuffled mean | real beats another decoder's shuffled mean |", "|---|---|---|"]
    result = {"decoders": {}, "metrics": {}, "skipped": skipped}
    pairs = list(itertools.permutations(names, 2))
    for k in METRICS:
        own = np.mean([sign[k] * (real[k][n] - null[k][n]) > 0 for n in names])
        cross = np.mean([sign[k] * (real[k][x] - null[k][y]) > 0 for x, y in pairs])
        result["metrics"][k] = {"own": float(own), "cross": float(cross)}
        lines.append(f"| {k} | {own:.0%} | {cross:.1%} |")

    lines += ["\n| decoder | Chamfer real | Chamfer shuffled | own-object rank real | rank shuffled |", "|---|---|---|---|---|"]
    for n in names:
        result["decoders"][n] = {"n_null": len(runs[n]["null"]), "real": {k: real[k][n] for k in METRICS},
                                 "null": {k: null[k][n] for k in METRICS}}
        c, r = "mean Chamfer", "rank of own object"
        lines.append(f"| {n.removesuffix('.json').replace('eval_test_k5_s100', '').replace('gen/', '')} | {real[c][n]:.4f} | "
                     f"{null[c][n]:.4f} | {real[r][n]:.1f} | {null[r][n]:.1f} |")

    gain = {k: [sign[k] * (real[k][n] - null[k][n]) for n in names] for k in METRICS}
    cd = [-real["mean Chamfer"][n] for n in names]
    result["spearman"] = {"Chamfer vs identity gain": spearman(cd, gain["rank of own object"]),
                          "Chamfer vs Chamfer gain": spearman(cd, gain["mean Chamfer"]),
                          "shuffled Chamfer vs real Chamfer": spearman([-null["mean Chamfer"][n] for n in names], cd)}
    lines.append("\nSpearman across decoders: " + "; ".join(f"{k} {v:+.2f}" for k, v in result["spearman"].items()) + ".")

    # sharpest reversal: lowest shuffled Chamfer against real decoders it beats, paired over 72 categories
    best = min(names, key=lambda n: null["mean Chamfer"][n])
    nul = np.mean([r["cd"] for r in runs[best]["null"]], 0)
    cat = np.array(runs[best]["real"]["obj"]) // 10
    rng = np.random.default_rng(0)
    cats = np.unique(cat)
    draw = rng.integers(len(cats), size=(10_000, len(cats)))
    lines.append(f"\nReal decoders with a higher mean Chamfer than shuffled `{best}` ({null['mean Chamfer'][best]:.4f}, "
                 f"rank {null['rank of own object'][best]:.1f}):\n")
    lines += ["| real decoder | Chamfer | extra error vs shuffled | 95% CI over 72 categories | own-object rank |", "|---|---|---|---|---|"]
    result["reversals"] = {"shuffled": best, "decoders": {}}
    for n in names:
        r = runs[n]["real"]
        if r["cd"].mean() <= nul.mean():
            continue
        assert r["obj"] == runs[best]["real"]["obj"]
        d = np.array([(r["cd"] - nul)[cat == c].mean() for c in cats])
        lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5])
        result["reversals"]["decoders"][n] = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)]}
        lines.append(f"| {n.removesuffix('.json')} | {r['cd'].mean():.4f} | {d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                     f"{real['rank of own object'][n]:.1f} |")
    lines.append(f"\nChance rank is 72.5 of 144. Skipped {len(skipped)} files without a usable pair of score files.")
    text = "\n".join(lines) + "\n"
    Path(a.out + ".json").write_text(json.dumps(result, indent=1))
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
