"""Re-score the Neuro-3D encoder audit under several epoch-selection rules. No retraining.

Reads the per-epoch metrics.jsonl files written by n3d.encoder, from run folders or .tar files.

    python audit_selection.py ~/recovery/3deeg-runs
    python audit_selection.py records.tar arrays-1.tar --out audit_selection

Rules, all reported as 72-way category top-1 on the test objects:
  val_nll   epoch with the lowest validation NLL (the rule in n3d.audit)
  val_top1  epoch with the best validation top-1; tied epochs are averaged
  last20    mean over the last 20 epochs (no selection, less noisy than one epoch)
  final     last epoch (no selection)
  test_max  epoch with the best test top-1 (the published code's rule; optimistic)

Intervals resample participants (seeds averaged first). Only NumPy is needed.
"""
import argparse
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

NAME = re.compile(r"^(?P<prefix>.+)_(?P<sub>sub\d+)_(?P<split>ours|upstream)_s(?P<seed>\d+)$")
CHANCE = 1 / 72
RULES = ("val_nll", "val_top1", "last20", "final", "test_max")


def read_sources(paths):
    """Yield (run name, metrics text, config text or None, where)."""
    for path in map(Path, paths):
        files = {}
        if path.is_dir():
            for f in path.rglob("*"):
                if f.name in ("metrics.jsonl", "config.json") and NAME.match(f.parent.name):
                    files[(str(f.parent), f.name)] = f.read_text()
        else:
            with tarfile.open(path) as tar:
                for m in tar:
                    p = Path(m.name)
                    if m.isfile() and p.name in ("metrics.jsonl", "config.json") and NAME.match(p.parent.name):
                        files[(str(p.parent), p.name)] = tar.extractfile(m).read().decode()
        for (folder, name), text in sorted(files.items()):
            if name == "metrics.jsonl":
                yield Path(folder).name, text, files.get((folder, "config.json")), f"{path}:{folder}"


def is_null(name, config):
    """Shuffled-label run? Trust the saved config, then the run name."""
    if config:
        found = re.search(r'"shuffle_train"\s*:\s*(true|false)', config)
        if found:
            return found[1] == "true"
    return "null" in name.lower() or "shuf" in name.lower()


def score_run(text, split, expected_epochs):
    by_epoch = {}  # a resumed run can log an epoch twice; keep the later record
    for line in text.splitlines():
        if line.strip():
            r = json.loads(line)
            if "test_shape_top1" in r:
                by_epoch[r["epoch"]] = r
    recs = [by_epoch[e] for e in sorted(by_epoch)]
    if len(recs) != expected_epochs:
        return None, len(recs)
    test = np.array([r["test_shape_top1"] for r in recs])
    out = {"last20": test[-20:].mean(), "final": test[-1], "test_max": test.max()}
    if split == "ours":
        nll = np.array([r["val_shape_nll"] for r in recs])
        top1 = np.array([r["val_shape_top1"] for r in recs])
        out["val_nll"] = test[nll.argmin()]
        out["val_top1"] = test[top1 == top1.max()].mean()
        out["val_nll_epoch"] = recs[int(nll.argmin())]["epoch"]
        out["val_top1_n_tied"] = int((top1 == top1.max()).sum())
    return {k: float(v) for k, v in out.items()}, len(recs)


def interval(x, rng, n=10_000):
    x = np.asarray(x)
    if len(x) < 2:
        return [float("nan")] * 2
    return np.percentile(x[rng.integers(len(x), size=(n, len(x)))].mean(1), [2.5, 97.5]).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--epochs", type=int, default=200, help="runs with a different length are skipped")
    ap.add_argument("--exclude", default=None, help="regex of run names to leave out")
    ap.add_argument("--out", default="audit_selection")
    a = ap.parse_args()

    groups, seen, skipped = defaultdict(lambda: defaultdict(dict)), {}, []
    for name, text, config, where in read_sources(a.sources):
        if a.exclude and re.search(a.exclude, name):
            continue
        m = NAME.match(name)
        key = (("shuffled" if is_null(name, config) else "real") + " / " + m["split"], m["sub"], m["seed"])
        s, n = score_run(text, m["split"], a.epochs)
        if s is None:
            skipped.append(f"{name} ({n} epochs)")
            continue
        if key in seen:
            if seen[key][1] == text:
                continue
            sys.exit(f"two different runs for {key}:\n  {seen[key][0]}\n  {where}\nUse --exclude to pick one.")
        seen[key] = (where, text)
        groups[key[0]][m["sub"]][m["seed"]] = s
    if not groups:
        sys.exit("no complete audit runs found" + (f"; skipped: {skipped}" if skipped else ""))

    lines, result = [], {"skipped": skipped, "groups": {}}
    means = {}  # group -> rule -> {participant: seed mean}
    for g in sorted(groups):
        subs = groups[g]
        n_runs = sum(map(len, subs.values()))
        lines += [f"\n### {g}: {len(subs)} participants, {n_runs} runs\n",
                  "| epoch chosen by | test top-1 | 95% CI over participants | share of test_max gain lost |",
                  "|---|---|---|---|"]
        means[g] = {r: {p: np.mean([s[r] for s in seeds.values()]) for p, seeds in subs.items()}
                    for r in RULES if all(r in s for seeds in subs.values() for s in seeds.values())}
        top = np.mean(list(means[g]["test_max"].values()))
        out = {}
        for r, per in means[g].items():
            x = list(per.values())
            lo, hi = interval(x, np.random.default_rng(0))
            share = (top - np.mean(x)) / (top - CHANCE) if top > CHANCE else float("nan")
            out[r] = {"mean": float(np.mean(x)), "ci95": [lo, hi], "share_lost": float(share)}
            lines.append(f"| {r} | {np.mean(x):.2%} | [{lo:.2%}, {hi:.2%}] | "
                         + ("" if r == "test_max" else f"{share:.0%}") + " |")
        result["groups"][g] = {"rules": out, "runs": subs}

    if {"real / ours", "shuffled / ours"} <= means.keys():
        real, null = means["real / ours"], means["shuffled / ours"]
        both = sorted(real["final"].keys() & null["final"].keys())
        lines += [f"\n### real minus shuffled labels, paired over {len(both)} participants\n",
                  "| epoch chosen by | difference (points) | 95% CI |", "|---|---|---|"]
        result["real_minus_shuffled"] = {}
        for r in RULES:
            d = [real[r][p] - null[r][p] for p in both]
            lo, hi = interval(d, np.random.default_rng(0))
            result["real_minus_shuffled"][r] = {"mean": float(np.mean(d)), "ci95": [lo, hi]}
            lines.append(f"| {r} | {100 * np.mean(d):+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    lines.append(f"\nChance: {CHANCE:.2%}.")
    if skipped:
        lines.append("Skipped, incomplete or different length: " + ", ".join(skipped))
    text = "\n".join(lines).strip() + "\n"
    Path(a.out + ".json").write_text(json.dumps(result, indent=1))
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
