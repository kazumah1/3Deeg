"""Replay the historical matched-noise EEG comparison using object scores and NumPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ['0', '1', '2', '3', '4', 'pooled']


def read_costs(path):
    records = {}
    with path.open(newline='') as out:
        for row in csv.DictReader(out):
            key = (row['category'], row['object'], row['draw'])
            if key in records or row['draw'] not in LABELS:
                raise ValueError(f'Invalid or duplicate score {key}')
            values = np.array([float(row[k]) for k in ['correct','swapped','medoid']])
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f'Invalid surface error for {key}')
            records[key] = row['donor'], values
    categories = sorted({c for c, _, _ in records})
    objects = {obj for _, obj, _ in records}
    if len(categories) != 72 or len(objects) != 144 or len(records) != 864:
        raise ValueError('Expected 72 categories, 144 objects and 864 rows')
    result = []
    for category in categories:
        pair = sorted({obj for c, obj, _ in records if c == category})
        if len(pair) != 2:
            raise ValueError(f'Incomplete pair for {category}')
        costs = np.empty((2, 6, 3))
        for j, obj in enumerate(pair):
            for k, draw in enumerate(LABELS):
                donor, costs[j,k] = records[category, obj, draw]
                if donor != pair[1-j]:
                    raise ValueError(f'Incorrect swap donor for {obj}')
            np.testing.assert_array_equal(costs[j,:,2], np.repeat(costs[j,0,2],6))
        result.append(costs.mean(axis=0))
    return np.stack(result)


def summarize(costs):
    single = costs[:,:5].mean(axis=1)
    pooled = costs[:,5]
    draws = np.random.default_rng(20261124).integers(72, size=(10000,72))
    def interval(center, samples):
        return [float(center), *np.quantile(samples, [.005,.995]).tolist()]
    def gain(a, b):
        return interval(100*(1-a.mean()/b.mean()),
                        100*(1-a[draws].mean(axis=1)/b[draws].mean(axis=1)))
    benefit_change = (pooled[:,1]-pooled[:,0]) - (single[:,1]-single[:,0])
    result = {}
    for name, group in [('single',single),('pooled',pooled)]:
        result[name] = dict(correct=float(group[:,0].mean()), swapped=float(group[:,1].mean()),
                            correct_vs_swapped=gain(group[:,0],group[:,1]),
                            correct_vs_medoid=gain(group[:,0],group[:,2]))
    result['pooling_gain_correct'] = gain(pooled[:,0],single[:,0])
    result['pooling_gain_swapped'] = gain(pooled[:,1],single[:,1])
    result['pooled_minus_single_absolute_swap_benefit'] = interval(benefit_change.mean(),benefit_change[draws].mean(1))
    result['per_draw_swap_gain'] = [gain(costs[:,k,0],costs[:,k,1]) for k in range(5)]
    result['categories_favoring_correct_at_all_five_draws'] = int((costs[:,:5,0] < costs[:,:5,1]).all(axis=1).sum())
    result['single_passes_both_controls'] = all(result['single'][k][1]>0 for k in ['correct_vs_swapped','correct_vs_medoid'])
    return result


def check(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError('Reference result fields differ')
        for key in actual:
            check(actual[key], expected[key])
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--costs', type=Path, default=ROOT/'object_costs.csv')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = summarize(read_costs(args.costs))
    if args.check:
        check(result, json.loads((ROOT/'expected.json').read_text()))
        print('Passed. All historical single-draw and five-draw comparisons reproduced.')
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
