#!/usr/bin/env python3
"""Serve a local EEG/point-cloud explorer. No source data is modified."""
import argparse
from collections import Counter
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primitive_decoder.geometry import matrix_from_rotation_6d, tokens_from_components


def load_cuboid_fit(path, kind):
    if not path.is_file():
        return {}
    fitted = np.load(path, allow_pickle=False)
    metrics = {}
    metric_path = path.with_name('per_object.csv')
    if metric_path.is_file():
        with metric_path.open(newline='', encoding='utf-8') as handle:
            metrics = {row['label']: dict(chamfer_squared=float(row['chamfer_squared'])) for row in csv.DictReader(handle)}
    result = {}
    for index, label in enumerate(fitted['labels']):
        centers, axes, extents = fitted['centers'][index], fitted['axes'][index], fitted['extents'][index]
        if centers.ndim == 1:
            centers, axes, extents = centers[None], axes[None], extents[None]
        result[str(label)] = dict(kind=kind, k=len(centers), components=[dict(center=center.tolist(), axes=axis.tolist(), extents=extent.tolist())
                                                                         for center, axis, extent in zip(centers, axes, extents)],
                                  **metrics.get(str(label), {}))
    return result


def load_superquadric_fit(path, kind):
    if not path.is_file():
        return {}
    fitted = np.load(path, allow_pickle=False)
    metrics = {}
    metric_path = path.with_name('per_object.csv')
    if metric_path.is_file():
        with metric_path.open(newline='', encoding='utf-8') as handle:
            metrics = {row['label']: dict(chamfer_squared=float(row['chamfer_squared'])) for row in csv.DictReader(handle)}
    result = {}
    for index, label in enumerate(fitted['labels']):
        centers, axes, scales, epsilons = (fitted[key][index] for key in ('centers', 'axes', 'scales', 'epsilons'))
        result[str(label)] = dict(
            kind=kind,
            primitive='superquadric',
            k=len(centers),
            components=[dict(center=center.tolist(), axes=axis.tolist(), scales=scale.tolist(),
                             epsilon_1=float(epsilon[0]), epsilon_2=float(epsilon[1]))
                        for center, axis, scale, epsilon in zip(centers, axes, scales, epsilons)],
            **metrics.get(str(label), {}),
        )
    return result


def category_from_label(label):
    """Return the category portion of a Neuro-3D object identifier."""
    return label.split('_', 1)[1].rsplit('_', 1)[0]


def components_from_tokens(tokens):
    """Convert the immutable (K, 12) decoder representation for browser drawing."""
    tokens = np.asarray(tokens, dtype=np.float32)
    if tokens.shape != (3, 12) or not np.isfinite(tokens).all():
        raise ValueError('Expected finite K=3 cuboid tokens with shape (3, 12)')
    axes = matrix_from_rotation_6d(tokens[:, 6:])
    extents = 2 * np.exp(tokens[:, 3:6])
    if not np.isfinite(axes).all() or not np.isfinite(extents).all() or np.any(extents <= 0):
        raise ValueError('Invalid cuboid rotation or extent in saved prediction')
    return [dict(center=center.tolist(), axes=axis.tolist(), extents=extent.tolist())
            for center, axis, extent in zip(tokens[:, :3], axes, extents)]


class FrozenReconstructions:
    """Read-only view of frozen Phase 2 predictions and established baselines."""
    SOURCES = {
        'fitted': ('Fitted K=3 cuboids', None, None),
        'category_template': ('Category-template cuboids', None, None),
        'linear': ('Linear decoder · correct EEG', 'linear', 'correct'),
        'mlp_correct': ('MLP decoder · correct EEG', 'mlp', 'correct'),
        'mlp_same_category': ('MLP decoder · same-category swapped EEG', 'mlp', 'same_category'),
    }

    def __init__(self, repo_root):
        self.root = repo_root / 'drive/runs/primitive_decoder/frozen_test_v1'
        template_path = self.root / 'reporting_v1/category_template_tokens.npz'
        fitted_path = repo_root / 'drive/runs/primitive_decoder/k3_cuboids_all/fitted_cuboids.npz'
        if not template_path.is_file() or not fitted_path.is_file():
            raise ValueError('Frozen Phase 2 reconstruction artifacts are unavailable')
        template = np.load(template_path, allow_pickle=False)
        self.templates = {str(label): tokens for label, tokens in zip(template['labels'], template['tokens'])}
        fitted = np.load(fitted_path, allow_pickle=False)
        self.fitted = {
            str(label): tokens_from_components(centers, axes, extents)
            for label, centers, axes, extents in zip(fitted['labels'], fitted['centers'], fitted['axes'], fitted['extents'])
        }
        self._archives = {}
        self._donors = {}
        for architecture in ('linear', 'mlp'):
            for seed in range(3):
                run_id = f'cuboid_full_v2_{architecture}_s{seed}'
                run_dir = self.root / run_id
                archive_path = run_dir / 'predictions.npz'
                donor_path = run_dir / 'donors.csv'
                if not archive_path.is_file() or not donor_path.is_file():
                    raise ValueError(f'Missing frozen Phase 2 artifact for {run_id}')
                archive = np.load(archive_path, allow_pickle=False)
                metadata = json.loads(str(archive['__metadata_json__']))
                if metadata.get('architecture') != architecture or metadata.get('seed') != seed or metadata.get('run_id') != run_id:
                    raise ValueError(f'Frozen prediction provenance mismatch in {run_id}')
                self._archives[(architecture, seed)] = (archive, metadata)
                with donor_path.open(newline='', encoding='utf-8') as handle:
                    self._donors[(architecture, seed)] = {
                        (row['condition'], row['recipient_id']): row['donor_id'] for row in csv.DictReader(handle)
                    }

    @property
    def labels(self):
        return sorted(self.templates)

    def reconstruction(self, label, source, seed):
        if source not in self.SOURCES:
            raise ValueError('Unknown frozen reconstruction source')
        if seed not in range(3):
            raise ValueError('Decoder seed must be 0, 1, or 2')
        if label not in self.templates:
            raise ValueError('Frozen Phase 2 reconstructions are available only for held-out variants 08 and 09')
        display_name, architecture, condition = self.SOURCES[source]
        if source == 'fitted':
            tokens, donor_id, provenance = self.fitted[label], label, {'source': 'fitted_target'}
        elif source == 'category_template':
            tokens, donor_id, provenance = self.templates[label], '', {'source': 'training_only_category_template'}
        else:
            archive, metadata = self._archives[(architecture, seed)]
            key = f'{condition}:{label}'
            if key not in archive:
                raise ValueError(f'Missing saved {condition} prediction for {label}')
            tokens = archive[key]
            donor_id = self._donors[(architecture, seed)].get((condition, label), label if condition == 'correct' else '')
            if condition == 'same_category' and (not donor_id or category_from_label(donor_id) != category_from_label(label) or donor_id == label):
                raise ValueError(f'Invalid same-category donor mapping for {label}')
            provenance = dict(metadata, condition=condition)
        return dict(
            label=label,
            source=source,
            source_name=display_name,
            seed=seed if architecture else None,
            recipient_id=label,
            donor_id=donor_id,
            category=category_from_label(label),
            components=components_from_tokens(tokens),
            provenance=provenance,
        )


class Dataset:
    def __init__(self, root, participant):
        self.repo_root = Path(__file__).resolve().parents[1]
        self.root = root / 'extracted'
        self.participant = participant
        self.labels = np.load(self.root / participant / 'name_label.npy', allow_pickle=False)
        self.eeg = {window: np.load(self.root / participant / f'process_data_{window}.npy', mmap_mode='r', allow_pickle=False)
                    for window in ['1s_250Hz', '6s_100Hz']}
        self.objects = []
        for label in sorted(set(self.labels.tolist())):
            category_id, name = label.split('_', 1)
            category, variant = name.rsplit('_', 1)
            path = self.root / 'point_cloud' / f'{name}.npy'
            if not category_id.isdigit() or not path.is_file():
                raise ValueError(f'Cannot map label to geometry: {label}')
            self.objects.append(dict(label=label, name=name, category=category, variant=variant,
                                     trials=np.flatnonzero(self.labels == label).tolist()))
        for window, data in self.eeg.items():
            if data.shape != (len(self.labels), 64, 250 if window == '1s_250Hz' else 600):
                raise ValueError(f'Unexpected EEG shape: {window}: {data.shape}')
        benchmark_root = Path(__file__).resolve().parents[1] / 'benchmark'
        def k_from_path(path):
            return int(path.parent.name.split('_', 1)[0][1:])

        cuboid_paths = sorted((benchmark_root / 'k_oriented_cuboid').glob('k*_ten_object/fitted_cuboids.npz'),
                              key=k_from_path)
        superquadric_paths = sorted((benchmark_root / 'superquadric').glob('k*_ten_object/fitted_superquadrics.npz'),
                                    key=k_from_path)
        self.cuboid_fits = {
            'single': load_cuboid_fit(benchmark_root / 'oriented_cuboid/ten_object/fitted_cuboids.npz', 'single'),
            **{f'k{k_from_path(path)}': load_cuboid_fit(path, f'k{k_from_path(path)}') for path in cuboid_paths},
            **{f'sqk{k_from_path(path)}': load_superquadric_fit(path, f'sqk{k_from_path(path)}')
               for path in superquadric_paths},
            'k3_mlp_best_performing': load_cuboid_fit(
                benchmark_root / 'k_oriented_cuboid/k3_mlp_best_performing/fitted_cuboids.npz',
                'k3_mlp_best_performing'),
            'k3_linear_best_performing': load_cuboid_fit(
                benchmark_root / 'k_oriented_cuboid/k3_linear_best_performing/fitted_cuboids.npz',
                'k3_linear_best_performing'),
        }
        self.cuboid_fits = {kind: fits for kind, fits in self.cuboid_fits.items() if fits}
        self.evaluation_subsets = [
            dict(id='mlp_best_performing', name='MLP-best-performing', fit_kind='k3_mlp_best_performing',
                 labels=['23_fireplug_09', '10_bottle_09', '57_snowman_09']),
            dict(id='linear_best_performing', name='Linear-best-performing', fit_kind='k3_linear_best_performing',
                 labels=['45_mushroom_08', '12_camera_08', '50_pottery_08']),
        ]
        for subset in self.evaluation_subsets:
            available = set(self.cuboid_fits.get(subset['fit_kind'], {}))
            if set(subset['labels']) != available:
                raise ValueError(f"Unexpected labels in {subset['fit_kind']} cuboid artifact")
        self.frozen_reconstructions = FrozenReconstructions(self.repo_root)

    def summary(self):
        return dict(participant=self.participant, trials=len(self.labels), objects=self.objects,
                    categories=len({o['category'] for o in self.objects}),
                    repeats=dict(Counter(len(o['trials']) for o in self.objects)),
                    benchmark_objects=sorted(set().union(*[set(fits) for fits in self.cuboid_fits.values()]) if self.cuboid_fits else set()),
                    available_cuboid_fits=list(self.cuboid_fits),
                    evaluation_subsets=self.evaluation_subsets,
                    frozen_reconstruction_labels=self.frozen_reconstructions.labels,
                    frozen_reconstruction_sources=[dict(id=key, name=value[0]) for key, value in self.frozen_reconstructions.SOURCES.items()])

    def sample(self, trial, window):
        if window not in self.eeg or not 0 <= trial < len(self.labels):
            raise ValueError('Invalid trial or recording window')
        label = str(self.labels[trial])
        points = np.load(self.root / 'point_cloud' / f'{label.split("_", 1)[1]}.npy', allow_pickle=False)
        eeg = np.asarray(self.eeg[window][trial])
        if points.shape != (8192, 6) or not np.isfinite(points).all() or not np.isfinite(eeg).all():
            raise ValueError('Unexpected point-cloud shape or nonfinite data')
        return dict(label=label, trial=trial, window=window, hz=250 if window == '1s_250Hz' else 100,
                    points=points.tolist(), eeg=eeg.tolist(), std=float(eeg.std()))

    def cuboid(self, label, kind):
        if kind not in self.cuboid_fits or label not in self.cuboid_fits[kind]:
            raise ValueError('No fitted cuboid is available for this object and fit type')
        return dict(label=label, **self.cuboid_fits[kind][label])

    def frozen_reconstruction(self, label, source, seed):
        return self.frozen_reconstructions.reconstruction(label, source, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data/neuro-3d')
    parser.add_argument('--participant', choices=[f'sub{i:02d}' for i in range(1, 13)], default='sub01')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    dataset = Dataset(args.data_dir, args.participant)
    html = (Path(__file__).resolve().parents[1] / 'explorer/index.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlparse(self.path)
            try:
                if route.path == '/':
                    payload, mime = html, 'text/html; charset=utf-8'
                elif route.path == '/api/summary':
                    payload, mime = json.dumps(dataset.summary()).encode(), 'application/json'
                elif route.path == '/api/sample':
                    query = parse_qs(route.query)
                    sample = dataset.sample(int(query.get('trial', ['0'])[0]), query.get('window', ['1s_250Hz'])[0])
                    payload, mime = json.dumps(sample, allow_nan=False).encode(), 'application/json'
                elif route.path == '/api/cuboid':
                    query = parse_qs(route.query)
                    payload, mime = json.dumps(dataset.cuboid(query.get('label', [''])[0], query.get('kind', ['single'])[0]), allow_nan=False).encode(), 'application/json'
                elif route.path == '/api/frozen-reconstruction':
                    query = parse_qs(route.query)
                    payload, mime = json.dumps(dataset.frozen_reconstruction(
                        query.get('label', [''])[0],
                        query.get('source', ['fitted'])[0],
                        int(query.get('seed', ['0'])[0]),
                    ), allow_nan=False).encode(), 'application/json'
                else:
                    self.send_error(404)
                    return
            except (ValueError, OSError) as error:
                self.send_error(400, str(error))
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Explorer: http://127.0.0.1:{args.port} — {args.participant}, {len(dataset.objects)} objects. Ctrl+C stops it.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
