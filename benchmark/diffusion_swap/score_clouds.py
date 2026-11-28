"""Rebuild historical template and draw scores using the two paired prediction archives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def surface_distance(x, y):
    left = cKDTree(x).query(y)[0]
    right = cKDTree(y).query(x)[0]
    return np.mean(left**2) + np.mean(right**2)


def sample_mesh(geometry, mesh_id, indices):
    cloud = geometry[mesh_id, :, :3].astype(float)
    cloud -= cloud.mean(axis=0)
    cloud /= np.linalg.norm(cloud, axis=1).max()
    return cloud.astype(np.float32)[indices]


def category_medoid(clouds):
    costs = np.zeros((len(clouds), len(clouds)))
    for i, candidate in enumerate(clouds):
        for j in range(i):
            costs[i, j] = costs[j, i] = surface_distance(candidate, clouds[j])
    return clouds[costs.sum(axis=1).argmin()]


def adjusted_errors(medoid, samples, target):
    proposals = np.stack([draw[cKDTree(draw).query(medoid)[1]] for draw in samples])
    errors = [surface_distance((medoid + proposal) / 2, target) for proposal in proposals]
    pooled = (medoid + proposals.mean(axis=0)) / 2
    return [*errors, surface_distance(pooled, target)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['packed', 'correct', 'swapped', 'output']:
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    names = json.loads((args.packed / 'objects.json').read_text())['objects']
    categories, variants = zip(*(s.rsplit('_', 1) for s in names))
    categories, variants = np.array(categories), np.array(variants, dtype=int)
    geometry = np.load(args.packed / 'geometry_point_cloud_simple.npy', mmap_mode='r')
    indices = np.random.default_rng(0).choice(8192, 2048, replace=False)
    with np.load(args.correct) as correct, np.load(args.swapped) as swapped:
        ids = correct['obj']
        np.testing.assert_array_equal(ids, np.flatnonzero(variants >= 8))
        np.testing.assert_array_equal(ids, swapped['obj'])
        np.testing.assert_array_equal(correct['gt'], swapped['gt'])
        targets = correct['gt'][:, indices]
        own, other = correct['pred'], swapped['pred']
    if own.shape != (144, 5, 8192, 3) or other.shape != own.shape:
        raise ValueError('Expected two aligned 144-object, five-draw prediction archives')
    if np.array_equal(own, other) or not np.isfinite(own).all() or not np.isfinite(other).all():
        raise ValueError('The two forecast arms must be finite and distinct')
    rows = []
    for category in sorted(set(categories[ids])):
        train = np.flatnonzero((categories == category) & (variants < 7))
        queries = np.flatnonzero(categories[ids] == category)
        if len(train) != 7 or len(queries) != 2:
            raise ValueError(f'Unexpected category roster for {category}')
        medoid = category_medoid([sample_mesh(geometry, i, indices) for i in train])
        for j, peer in zip(queries, reversed(queries)):
            target = targets[j]
            np.testing.assert_allclose(target, sample_mesh(geometry, ids[j], indices), atol=1e-6)
            correct = adjusted_errors(medoid, own[j], target)
            swapped = adjusted_errors(medoid, other[j], target)
            unchanged = surface_distance(medoid, target)
            for i, label in enumerate(['0', '1', '2', '3', '4', 'pooled']):
                rows.append((category, names[ids[j]], names[ids[peer]], ids[j], label,
                             correct[i], swapped[i], unchanged))
    if len(rows) != 864:
        raise ValueError('Incomplete object scores')
    with args.output.open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['category','object','donor','index','draw','correct','swapped','medoid'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
