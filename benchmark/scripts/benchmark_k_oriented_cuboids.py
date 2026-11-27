#!/usr/bin/env python3
"""Fit deterministic PCA-oriented cuboids and score their union."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from benchmark_oriented_cuboids import sample_surface, selected_labels

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from primitive_decoder.metrics import geometry_metrics


MAX_ITERATIONS = 100
TOLERANCE = 1e-8


def fit_oriented_cuboid(xyz):
    center = xyz.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((xyz - center).T))
    axes = axes[:, ::-1]
    local = (xyz - center) @ axes
    lower, upper = local.min(axis=0), local.max(axis=0)
    return center + ((lower + upper) / 2) @ axes.T, axes, upper - lower


def farthest_point_initialization(xyz, k):
    centers = [xyz[np.argmax(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1))]]
    nearest = np.sum((xyz - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        center = xyz[np.argmax(nearest)]
        centers.append(center)
        nearest = np.minimum(nearest, np.sum((xyz - center) ** 2, axis=1))
    return np.stack(centers)


def cluster_points(xyz, k):
    """Run deterministic Lloyd k-means and return assignments and convergence metadata."""
    centers = farthest_point_initialization(xyz, k)
    for iteration in range(1, MAX_ITERATIONS + 1):
        distances = np.sum((xyz[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assignment = np.argmin(distances, axis=1)
        updated = np.empty_like(centers)
        for component in range(k):
            members = xyz[assignment == component]
            if len(members) == 0:
                updated[component] = xyz[np.argmax(np.min(distances, axis=1))]
            else:
                updated[component] = members.mean(axis=0)
        shift = np.max(np.linalg.norm(updated - centers, axis=1))
        centers = updated
        if shift <= TOLERANCE:
            return assignment, iteration, 'converged'
    return assignment, MAX_ITERATIONS, 'max_iterations'


def component_sample_counts(extents, total):
    areas = np.array([2 * (extent[0] * extent[1] + extent[0] * extent[2] + extent[1] * extent[2]) for extent in extents])
    raw = areas / areas.sum() * total
    counts = np.floor(raw).astype(int)
    remainder = total - counts.sum()
    if remainder:
        counts[np.argsort(raw - counts)[-remainder:]] += 1
    return counts


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_preview(path, target, rendered, label, score):
    """Write a dependency-free, fixed-camera SVG target-versus-cuboids preview."""
    def project(points):
        # Fixed isometric-like projection; global normalization makes both panels comparable.
        projected = points @ np.array([[0.866, -0.5], [0.0, 1.0], [0.5, 0.5]])
        return projected

    combined = np.concatenate((target, rendered))
    lo, hi = project(combined).min(0), project(combined).max(0)
    span = np.maximum(hi - lo, 1e-8)
    def circles(points, offset, color):
        view = (project(points[::8]) - lo) / span * 230 + np.array([offset + 15, 45])
        return ''.join(f'<circle cx="{x:.2f}" cy="{260-y:.2f}" r="0.8" fill="{color}"/>' for x, y in view)

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="300" viewBox="0 0 600 300">'
           f'<rect width="600" height="300" fill="white"/><text x="20" y="24" font-family="sans-serif" font-size="14">'
           f'{label} | normalized Chamfer={score:.4g}</text><text x="95" y="285" font-family="sans-serif">target</text>'
           f'<text x="385" y="285" font-family="sans-serif">K=3 cuboids</text>{circles(target, 0, "#1f77b4")}'
           f'{circles(rendered, 300, "#ff7f0e")}</svg>')
    path.write_text(svg, encoding='utf-8')


def main():
    root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=root / 'data/neuro-3d')
    parser.add_argument('--participant', choices=[f'sub{i:02d}' for i in range(1, 13)], default='sub01')
    parser.add_argument('--manifest', type=Path, help='CSV with a label column; omitting it uses all 576 training objects.')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--k', type=int, default=4, help='Number of cuboids to fit (default: 4).')
    parser.add_argument('--samples', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=20261017)
    parser.add_argument('--fscore-threshold', type=float, default=0.02)
    args = parser.parse_args()
    if not 1 <= args.k <= args.samples:
        raise ValueError('--k must be at least 1 and no greater than --samples')
    packed = args.data_dir / 'packed'
    extracted = args.data_dir / 'extracted'
    if packed.is_dir():
        metadata = json.loads((packed / 'objects.json').read_text(encoding='utf-8'))
        labels = np.asarray(metadata['objects'], dtype=str)
        point_clouds = np.load(packed / 'geometry_point_cloud_simple.npy', mmap_mode='r')
        if point_clouds.ndim != 3 or point_clouds.shape[0] != len(labels) or point_clouds.shape[2] < 3:
            raise ValueError('Packed point clouds must be (objects, points, >=3) and match objects.json')
        point_row = {label: index for index, label in enumerate(labels)}

        def load_xyz(label):
            return np.asarray(point_clouds[point_row[label], :, :3], dtype=np.float64)
    else:
        labels = np.load(extracted / args.participant / 'name_label.npy', allow_pickle=False).astype(str)

        def load_xyz(label):
            name = label.split('_', 1)[1]
            return np.load(extracted / 'point_cloud' / f'{name}.npy', allow_pickle=False)[:, :3].astype(np.float64, copy=False)
    objects = selected_labels(labels, args.manifest)
    if any(label not in labels for label in objects):
        raise ValueError('Manifest contains a label unavailable for this participant')
    output_dir = args.output_dir or root / 'benchmark/k_oriented_cuboid' / (f'k{args.k}_ten_object' if args.manifest else f'k{args.k}_training')
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, centers_all, axes_all, extents_all, rendered_all = [], [], [], [], []
    for index, label in enumerate(objects):
        category_id, name = label.split('_', 1)
        category, variant = name.rsplit('_', 1)
        xyz = load_xyz(label)
        started = perf_counter()
        assignment, iterations, status = cluster_points(xyz, args.k)
        components = [fit_oriented_cuboid(xyz[assignment == component]) for component in range(args.k)]
        fit_seconds = perf_counter() - started
        centers, axes, extents = (np.stack(values) for values in zip(*components))
        counts = component_sample_counts(extents, args.samples)
        started = perf_counter()
        surfaces = [sample_surface(center, axis, extent, count, np.random.default_rng(args.seed + index * args.k + component))
                    for component, (center, axis, extent, count) in enumerate(zip(centers, axes, extents, counts))]
        rendered = np.concatenate(surfaces)
        scores = geometry_metrics(rendered, xyz, args.fscore_threshold)
        evaluation_seconds = perf_counter() - started
        union_diagonal_squared = float(np.sum((xyz.max(axis=0) - xyz.min(axis=0)) ** 2))
        rows.append({'label': label, 'category_id': category_id, 'category': category, 'variant': variant, 'k': args.k,
                     'point_count': len(xyz), 'surface_samples': args.samples, 'fit_seconds': f'{fit_seconds:.9f}',
                     'evaluation_seconds': f'{evaluation_seconds:.9f}', 'chamfer_squared': f'{scores['chamfer_squared']:.9f}',
                     'chamfer_normalized': f'{scores['chamfer_normalized']:.9f}',
                     f'fscore@{args.fscore_threshold:g}': f'{scores[f"fscore@{args.fscore_threshold:g}"]:.9f}',
                     'convergence_status': status, 'iterations': iterations})
        centers_all.append(centers); axes_all.append(axes); extents_all.append(extents); rendered_all.append(rendered)

    with (output_dir / 'per_object.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(output_dir / 'fitted_cuboids.npz', labels=np.array(objects), centers=np.stack(centers_all),
                        axes=np.stack(axes_all), extents=np.stack(extents_all))
    chamfer_scores = np.array([float(row['chamfer_squared']) for row in rows])
    normalized_scores = np.array([float(row['chamfer_normalized']) for row in rows])
    fscore_scores = np.array([float(row[f'fscore@{args.fscore_threshold:g}']) for row in rows])
    summary = {'method': 'k_pca_aligned_oriented_bounding_cuboids', 'k': args.k, 'participant': args.participant,
               'objects': len(rows), 'points_per_object': int(point_clouds.shape[1]) if packed.is_dir() else 8192, 'surface_samples_per_object': args.samples,
               'seed': args.seed, 'manifest': str(args.manifest) if args.manifest else None,
               'clustering': 'deterministic farthest-point initialization followed by Lloyd k-means',
               'max_iterations': MAX_ITERATIONS, 'tolerance': TOLERANCE,
               'chamfer_definition': 'symmetric mean squared nearest-neighbor distance', 'fscore_threshold': args.fscore_threshold,
               'mean_chamfer_squared': float(chamfer_scores.mean()), 'median_chamfer_squared': float(np.median(chamfer_scores)),
               'mean_chamfer_normalized': float(normalized_scores.mean()), 'mean_fscore': float(fscore_scores.mean()),
               'total_fit_seconds': float(sum(float(row['fit_seconds']) for row in rows)),
               'total_evaluation_seconds': float(sum(float(row['evaluation_seconds']) for row in rows)),
               'source': {'data_dir': str(args.data_dir.resolve()), 'packed_objects': str((packed / 'objects.json').resolve()) if packed.is_dir() else None,
                          'packed_objects_sha256': sha256(packed / 'objects.json') if packed.is_dir() else None,
                          'packed_point_clouds': str((packed / 'geometry_point_cloud_simple.npy').resolve()) if packed.is_dir() else None}}
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    for name, index in {'good': int(np.argmin(normalized_scores)), 'median': int(np.argsort(normalized_scores)[len(rows) // 2]),
                        'poor': int(np.argmax(normalized_scores))}.items():
        save_preview(output_dir / f'preview_{name}.svg', load_xyz(objects[index]), rendered_all[index], objects[index], normalized_scores[index])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
