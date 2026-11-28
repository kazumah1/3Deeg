"""Replay the surface comparisons from category-level scores using NumPy."""
import argparse
import csv
from functools import lru_cache
from html import escape
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def holm(probabilities):
    """Holm-adjusted probabilities in the original order, including tied values."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or not values.size or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected a nonempty vector of probabilities in [0, 1]")
    order = np.argsort(values, kind="stable")
    corrected = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    answer = np.empty_like(corrected)
    answer[order] = np.minimum(1, corrected)
    return answer


@lru_cache(maxsize=4)
def signs(count):
    if count <= 12:
        return np.array(list(product([-1, 1], repeat=count)), dtype=np.int8)
    return np.random.default_rng(261143).choice(np.array([-1, 1], dtype=np.int8),
                                                size=(99999, count))


def sign_probability(differences):
    flips = signs(len(differences))
    # Use fixed-size batches to bound memory on machines with limited RAM.
    cutoff = abs(differences.mean()) - 1e-14
    hits = 0
    for batch in np.array_split(flips, max(1, len(flips) // 1000)):
        hits += np.count_nonzero(np.abs((batch * differences).mean(axis=1)) >= cutoff)
    if len(differences) <= 12:
        return hits / len(flips)
    return (hits + 1) / (len(flips) + 1)


def load_costs(directory):
    values = {}
    with (directory / "category_costs.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            cats = values.setdefault(row["contrast"], {})
            key = row["category"]
            if not key or key in cats:
                raise ValueError(f"Missing or duplicate category for {row['contrast']}")
            costs = [float(row[k]) for k in ("method_cost", "control_cost")]
            if not np.isfinite(costs).all() or costs[0] < 0 or costs[1] <= 0:
                raise ValueError(f"Invalid surface costs for {key}")
            cats[key] = costs
    return values


def calculate(directory):
    config = json.loads((directory / "claims.json").read_text())
    ledger = load_costs(directory)
    results = []
    for key, claim in config["claims"].items():
        comparisons = []
        for contrast in claim["comparisons"]:
            cats = ledger.pop(contrast["id"])
            if len(cats) != contrast["categories"]:
                raise ValueError(f"Incomplete category roster for {contrast['id']}")
            method, control = np.array([cats[c] for c in sorted(cats)]).T
            draws = np.random.default_rng(contrast["bootstrap_seed"]).integers(
                len(cats), size=(10000, len(cats)))
            gain = 100 * (1 - method.mean() / control.mean())
            boot = 100 * (1 - method[draws].mean(axis=1) / control[draws].mean(axis=1))
            low, high = np.quantile(boot, [.005, .995])
            np.testing.assert_allclose([gain, low, high], contrast["archived_estimate_99"],
                                       atol=1e-8, rtol=0, err_msg=contrast["id"])
            two_sided = sign_probability(control - method)
            comparisons.append(dict(id=contrast["id"], panel=contrast["panel"],
                                    control=contrast["control"], categories=len(cats),
                                    objects=contrast["objects"], gain=gain, low=low, high=high,
                                    sign_p=two_sided, directed_p=two_sided if gain > 0 else 1.0))
        limiting = max(comparisons, key=lambda c: c["directed_p"])
        results.append(dict(key=key, title=claim["title"], input_budget=claim["input_budget"],
                            comparisons=comparisons, p=limiting["directed_p"], limiting=limiting["id"]))
    if ledger:
        raise ValueError("The input includes comparisons absent from the design")
    for claim, corrected in zip(results, holm([r["p"] for r in results]), strict=True):
        claim["holm_p"] = corrected
    return results


def html_summary(results, precision=None):
    def e(value):
        return escape(str(value))
    def prob(v):
        return f"{v:.5f}".rstrip("0").rstrip(".")
    overview, details = [], []
    for number, claim in enumerate(results, 1):
        refined = precision["claims"][claim["key"]]["adjusted_p"] if precision else None
        fine = f"<td>{refined:.6f}</td>" if refined is not None else ""
        overview.append(f'<tr><td><a href="#c{number}">{e(claim["title"])}</a></td>'
                        f'<td>{prob(claim["p"])}</td><td>{prob(claim["holm_p"])}</td>{fine}</tr>')
        rows = []
        for c in claim["comparisons"]:
            rows.append(f'<tr><td>{e(c["panel"])}</td><td>{e(c["control"])}</td>'
                        f'<td>{c["objects"]}</td><td>{c["categories"]}</td>'
                        f'<td>{c["gain"]:+.2f}%</td><td>[{c["low"]:.2f}, {c["high"]:.2f}]</td>'
                        f'<td>{prob(c["sign_p"])}</td></tr>')
        details.append(f'<section id="c{number}"><h2>{e(claim["title"])}</h2>'
                       f'<p>{e(claim["input_budget"])}</p><div><table><thead><tr>'
                       '<th>Object set</th><th>Comparator</th><th>Objects</th><th>Categories</th>'
                       '<th>Error reduction</th><th>99% interval (%)</th><th>Sign-flip p</th>'
                       '</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div></section>')
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Neural shape decoding · result replay</title>
<style>body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#142e32;background:#fafaf7}main{max-width:61rem;margin:auto;padding:2.5rem clamp(1rem,4vw,3rem)}h1{line-height:1.1}h2{font-size:1.25rem}div{overflow:auto}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.5rem .7rem;border-bottom:1px solid #cfdad8;font-variant-numeric:tabular-nums}th{color:#205e58}a{color:#155d59}section{margin:2.5rem 0}th,td{white-space:nowrap}td:first-child{white-space:normal}section:target{outline:2px solid #437674;outline-offset:.4rem}</style><main><h1>Which neural shape claims hold up?</h1>
<p>Each row asks whether every required control and object panel supports an improvement. The first probability uses the weakest required comparison. The second applies Holm’s adjustment across the eight selected claims. The precision check uses two million draws in the larger panels. A value at or below 0.05 clears this retrospective sensitivity check.</p>
<p>All 28 effect estimates and category-bootstrap intervals were recalculated from category costs. A positive percentage indicates lower surface error. The studies share objects and participants. The adjustment covers only these eight selected claims. Independent confirmation requires new evidence.</p>
<div><table><thead><tr><th>Claim</th><th>Joint p</th><th>Adjusted p</th>""" + ("<th>Refined adjusted p</th>" if precision else "") + """</tr></thead><tbody>""" + "".join(overview) + "</tbody></table></div>" + "".join(details) + "</main></html>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--html", type=Path, help="Write a standalone HTML report")
    parser.add_argument("--json", type=Path, help="Write the recalculated full-precision results")
    parser.add_argument("--check", action="store_true", help="Also verify the archived sensitivity results")
    args = parser.parse_args()
    results = calculate(args.data)
    if args.check:
        expected = json.loads((args.data / "expected.json").read_text())
        if set(expected) != {c["key"] for c in results}:
            raise ValueError("Claim roster differs from the archive")
        for c in results:
            np.testing.assert_allclose([c["p"], c["holm_p"]], expected[c["key"]], atol=1e-12, rtol=0)
    if args.html:
        precision_file = args.data / "precision.json"
        precision = json.loads(precision_file.read_text()) if precision_file.exists() else None
        args.html.write_text(html_summary(results, precision))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2)+"\n")
    for c in results:
        print(f'{c["key"]:18s}  joint p={c["p"]:.5f}  adjusted p={c["holm_p"]:.5f}')
    print(f'Verified {sum(len(c["comparisons"]) for c in results)} archived estimates and 99% intervals.')


if __name__ == "__main__":
    main()
