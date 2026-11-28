"""Replay a neural movie choice and score its frozen surface on each mesh draw."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["study", "panel", "category", "gallery", "query"]
SCORES = [f"score{i}" for i in range(4)]
COSTS = [f"c{i}" for i in range(4)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path, key, required):
    table = pd.read_csv(path, dtype={k: str for k in key})
    require(set(key + required) <= set(table.columns), f"Missing columns in {path}")
    require(not table[key + required].isna().any().any(), f"Missing values in {path}")
    require(not table.duplicated(key).any(), f"Duplicate keys in {path}")
    return table.set_index(key).sort_index()


def slots(values, low=0):
    require(values.isin(range(low, 4)).all(), "Invalid candidate slot")
    return values.to_numpy(dtype=int)


def evaluate(inputs, ledger, predictions=None):
    scores = read_table(inputs, KEY, SCORES)
    matrix = scores[SCORES].to_numpy(dtype=float)
    require(np.isfinite(matrix).all(), "Nonfinite input score")
    require(scores.groupby(level=KEY[:-1]).size().eq(4).all(), "Expected four queries per gallery")
    if predictions:
        submitted = read_table(predictions, KEY, ["pick"])
        require(submitted.index.equals(scores.index), "Submission keys differ from inputs")
        picks = slots(submitted.pick)
    else:
        require(((matrix == matrix.max(axis=1, keepdims=True)).sum(axis=1) == 1).all(),
                "Tied maxima require an explicit pick")
        picks = matrix.argmax(axis=1)
    decisions = pd.Series(picks, index=scores.index)
    costs = read_table(ledger, KEY + ["sample"], ["truth", "clock", "prior", "peer", "base"] + COSTS)
    require(costs.index.droplevel("sample").unique().equals(scores.index), "Cost keys differ from inputs")
    require(costs.groupby(level=KEY).size().eq(2).all(), "Expected two mesh samples per query")
    for col in ["truth", "clock", "prior", "peer"]:
        slots(costs[col], -1 if col in ("prior", "peer") else 0)
        require(costs[col].groupby(level=KEY).nunique().eq(1).all(), f"Inconsistent {col} across draws")
    surface = costs[["base"] + COSTS].to_numpy(dtype=float)
    require(np.isfinite(surface).all() and (surface >= 0).all(), "Invalid surface loss")

    rows = costs.reset_index()
    rows["pick"] = decisions.reindex(costs.index.droplevel("sample")).to_numpy()
    output = {}
    for (study, panel, sample), group in rows.groupby(["study", "panel", "sample"]):
        expected = {"Core": {"grade", "measure"}, "EEG": {"grade", "alternate"}}
        require(study in expected and sample in expected[study], "Unrecognized study or mesh draw")
        g = group.sort_values(["category", "gallery", "truth"]).reset_index(drop=True)
        require(g.groupby(["category", "gallery"]).truth.apply(lambda x: list(x) == list(range(4))).all(),
                "Every gallery must have exactly one target per candidate")
        loss = g[COSTS].to_numpy()
        pos = np.arange(len(g))
        pick, truth, clock = (slots(g[c]) for c in ["pick", "truth", "clock"])
        prior = slots(g.prior, -1)
        g["own"] = loss[pos, pick]
        g["timing"] = loss[pos, clock]
        g["gallery_only"] = np.where(prior < 0, g.base, loss[pos, prior])
        g["oracle"] = loss[pos, truth]
        gallery_picks = pick.reshape(-1, 4).repeat(4, axis=0)
        rival_picks = gallery_picks[np.arange(4) != truth[:, None]].reshape(-1, 3)
        g["swap"] = loss[pos[:, None], rival_picks].mean(axis=1)
        refs = ["base", "timing", "gallery_only", "swap"]
        if study == "Core":
            peer = slots(g.peer)
            peer_row = pos - truth + peer
            require((peer != truth).all() and np.array_equal(peer[peer_row], truth), "Invalid peer map")
            g["mate"] = loss[pos, pick[peer_row]]
            refs.append("mate")
        g["accuracy"] = pick == truth
        g["time_accuracy"] = clock == truth
        g["accuracy_minus_time"] = g.accuracy.astype(float) - g.time_accuracy
        means = g.groupby("category").mean(numeric_only=True)
        count = len(means)
        seed = 261129 if study == "Core" else 261128
        draws = np.random.default_rng(seed).integers(count, size=(10000, count))
        def summarize(values, comparator=None):
            x = means[values].to_numpy()
            point, boot = x.mean(), x[draws].mean(axis=1)
            if comparator:
                y = means[comparator].to_numpy()
                denom = y[draws].mean(axis=1)
                require((denom > 0).all(), "Relative gain undefined for zero control error")
                point, boot = 100 * (1 - point / y.mean()), 100 * (1 - boot / denom)
            return [float(point), *np.quantile(boot, [.005, .995]).tolist()]
        panel_scores = {k: summarize(k) for k in ["accuracy", "time_accuracy", "accuracy_minus_time"]}
        for ref in refs:
            panel_scores["own_vs_" + ref] = summarize("own", ref)
        panel_scores["oracle_vs_base"] = summarize("oracle", "base")
        output[f"{study}_{panel}_{sample}"] = panel_scores
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("costs", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = evaluate(args.inputs, args.costs, args.predictions)
    report = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
