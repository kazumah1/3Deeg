"""Is the best-test-epoch score a better training length, or a lucky epoch?

If the gain came from stopping at the right time, the epoch that is best for other people (or for the
other seed) should also be good here. Every rule below reads test scores, so none is a valid way to
report accuracy; they bound how much a better stopping time could be worth.

    python benchmark/epoch_selection/transfer.py ~/recovery/3deeg-audit-runs --out benchmark/epoch_selection/transfer

Rules (72-way category top-1 on the 144 test objects; tied epochs are averaged):
  test_max      best epoch of this run on its own test curve
  common_best   the one epoch with the highest mean over all runs in the group
  other_people  best epoch of the mean curve of the other participants (both seeds)
  other_seed    best epoch of the same participant's other seed
  all_epochs    mean over all epochs (a randomly chosen epoch)
Intervals resample participants.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_selection import CHANCE, interval, is_null, NAME, read_sources

RULES = ("test_max", "common_best", "other_people", "other_seed", "all_epochs")


def at_best(select, score):
    return float(score[select == select.max()].mean())


def curves(source):
    g = defaultdict(dict)
    for name, text, config, _ in read_sources([source]):
        m = NAME.match(name)
        recs = {r["epoch"]: r["test_shape_top1"] for r in map(json.loads, filter(str.strip, text.splitlines()))
                if "test_shape_top1" in r}
        if len(recs) != 200:
            raise SystemExit(f"{name}: {len(recs)} epochs")
        key = ("shuffled" if is_null(name, config) else "real") + " / " + m["split"]
        g[key][m["sub"], int(m["seed"])] = np.array([recs[e] for e in sorted(recs)])
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result, lines = {}, []
    for g, c in sorted(curves(a.source).items()):
        subs = sorted({s for s, _ in c})
        all_mean = np.mean(list(c.values()), 0)
        per = {r: [] for r in RULES}
        for p in subs:
            others = np.mean([v for (q, _), v in c.items() if q != p], 0)
            mine = {s: c[p, s] for s in (0, 1)}
            row = {"test_max": [v.max() for v in mine.values()],
                   "common_best": [at_best(all_mean, v) for v in mine.values()],
                   "other_people": [at_best(others, v) for v in mine.values()],
                   "other_seed": [at_best(mine[1 - s], mine[s]) for s in mine],
                   "all_epochs": [v.mean() for v in mine.values()]}
            for r in RULES:
                per[r].append(np.mean(row[r]))
        top = np.mean(per["test_max"]) - CHANCE
        lines += [f"\n### {g}: {len(subs)} participants, {len(c)} runs (best common epoch {int(all_mean.argmax())})\n",
                  "| epoch chosen by | test top-1 | 95% CI over participants | share of test_max gain kept |",
                  "|---|---|---|---|"]
        result[g] = {}
        for r in RULES:
            lo, hi = interval(per[r], np.random.default_rng(0))
            m = float(np.mean(per[r]))
            result[g][r] = {"mean": m, "ci95": [lo, hi], "per_participant": dict(zip(subs, map(float, per[r])))}
            lines.append(f"| {r} | {m:.2%} | [{lo:.2%}, {hi:.2%}] | {(m - CHANCE) / top:.0%} |")
        # distance between the two seeds' best epochs, versus two random epochs (expected 66.7 of 200)
        d = [abs(int(c[p, 0].argmax()) - int(c[p, 1].argmax())) for p in subs]
        result[g]["seed_best_epoch_gap"] = d
        lines.append(f"\nMedian gap between the two seeds' best epochs: {np.median(d):.0f} epochs.")
    text = "\n".join(lines).strip() + f"\n\nChance: {CHANCE:.2%}.\n"
    Path(a.out + ".json").write_text(json.dumps(result, indent=1))
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
