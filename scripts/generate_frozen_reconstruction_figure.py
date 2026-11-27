#!/usr/bin/env python3
"""Create one deterministic, read-only SVG comparison from frozen Phase 2 artifacts.

The default label is the lexically first held-out object.  This selection rule is
fixed before looking at reconstruction quality, and every panel uses the same
camera, centre, and scale.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primitive_decoder.geometry import tokens_from_components


def rotation(points: np.ndarray) -> np.ndarray:
    """A fixed level side camera: yaw=.70, pitch=0, roll=0."""
    yaw, pitch = .70, 0.
    x = points[:, 0] * np.cos(yaw) + points[:, 2] * np.sin(yaw)
    z = -points[:, 0] * np.sin(yaw) + points[:, 2] * np.cos(yaw)
    y = points[:, 1] * np.cos(pitch) - z * np.sin(pitch)
    z = points[:, 1] * np.sin(pitch) + z * np.cos(pitch)
    return np.column_stack((x, y, z))


def point_panel_svg(points: np.ndarray, center: np.ndarray, radius: float, x0: int, title: str) -> str:
    width, height = 310, 310
    coordinates = points[:, :3]
    normalized = (coordinates - center) / radius
    view = rotation(normalized)
    order = np.argsort(view[:, 2])
    view = view[order]
    scale = 102
    circles = ''.join(
        f'<circle cx="{x0 + width / 2 + point[0] * scale:.2f}" cy="{height / 2 - point[1] * scale:.2f}" '
        f'r="1.25" fill="rgb({int(np.clip(color[0], 0, 1) * 255)},{int(np.clip(color[1], 0, 1) * 255)},{int(np.clip(color[2], 0, 1) * 255)})" '
        f'fill-opacity="{.48 + .38 * (point[2] + 1) / 2:.3f}"/>'
        for point, color in zip(view, points[order, 3:6])
    )
    return (
        f'<g><rect x="{x0}" y="0" width="{width}" height="{height}" rx="10" fill="#101923"/>'
        f'<text x="{x0 + 14}" y="28" fill="#e4edf4" font-size="15" font-family="system-ui, sans-serif">{html.escape(title)}</text>'
        f'{circles}</g>'
    )


def cuboid_panel_svg(tokens: np.ndarray, center: np.ndarray, radius: float, x0: int, title: str) -> str:
    """Draw only the three transparent oriented-cuboid meshes, never sampled points."""
    width, height, scale = 310, 310, 102
    signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=np.float32)
    faces = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    component_colors = ('#f3b06b', '#8ad5ff', '#cf9cff')
    from primitive_decoder.geometry import matrix_from_rotation_6d
    all_faces = []
    for component_index, token in enumerate(np.asarray(tokens, dtype=np.float32)):
        axes = matrix_from_rotation_6d(token[6:])
        half = np.exp(token[3:6])
        vertices = token[:3] + (signs * half) @ axes.T
        view = rotation((vertices - center) / radius)
        for face in faces:
            all_faces.append((float(view[list(face), 2].mean()), component_index, view[list(face)]))
    polygons = []
    for _, component_index, vertices in sorted(all_faces, key=lambda item: item[0]):
        coordinates = ' '.join(f'{x0 + width / 2 + point[0] * scale:.2f},{height / 2 - point[1] * scale:.2f}' for point in vertices)
        color = component_colors[component_index]
        polygons.append(f'<polygon points="{coordinates}" fill="{color}" fill-opacity=".38" stroke="{color}" stroke-width="1.2" stroke-opacity=".92"/>')
    return (
        f'<g><rect x="{x0}" y="0" width="{width}" height="{height}" rx="10" fill="#101923"/>'
        f'<text x="{x0 + 14}" y="28" fill="#e4edf4" font-size="15" font-family="system-ui, sans-serif">{html.escape(title)}</text>'
        f'{"".join(polygons)}</g>'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--seed', type=int, choices=range(3), default=0)
    parser.add_argument('--label', help='Held-out object ID. Defaults to lexical-first held-out object.')
    parser.add_argument('--out', type=Path, help='New SVG path; never overwrites an existing figure.')
    args = parser.parse_args()
    root = args.root.resolve()
    phase2 = root / 'drive/runs/primitive_decoder/frozen_test_v1'
    template_archive = np.load(phase2 / 'reporting_v1/category_template_tokens.npz', allow_pickle=False)
    templates = {str(label): value for label, value in zip(template_archive['labels'], template_archive['tokens'])}
    label = args.label or sorted(templates)[0]
    if label not in templates:
        raise ValueError(f'{label} is not a held-out object with a frozen category template')
    out = args.out or phase2 / 'reporting_v1' / f'poster_comparison_{label}_seed{args.seed}_side_geometry_rgb_fixed.svg'
    provenance_out = out.with_suffix('.provenance.json')
    if out.exists() or provenance_out.exists():
        raise FileExistsError(f'Refusing to overwrite existing artifact: {out}')

    objects = json.loads((root / 'drive/data/neuro-3d/packed/objects.json').read_text())['objects']
    row = {str(object_id): i for i, object_id in enumerate(objects)}.get(label)
    if row is None:
        raise ValueError(f'No packed point cloud for {label}')
    target_cloud = np.asarray(np.load(root / 'drive/data/neuro-3d/packed/geometry_point_cloud_simple.npy', mmap_mode='r')[row])
    target_points = target_cloud[:, :3]
    fitted_archive = np.load(root / 'drive/runs/primitive_decoder/k3_cuboids_all/fitted_cuboids.npz', allow_pickle=False)
    fitted = {str(object_id): tokens_from_components(c, a, e) for object_id, c, a, e in zip(
        fitted_archive['labels'], fitted_archive['centers'], fitted_archive['axes'], fitted_archive['extents'])}
    if label not in fitted:
        raise ValueError(f'No fitted K=3 target for {label}')

    def prediction(architecture: str, condition: str) -> tuple[np.ndarray, dict]:
        run_id = f'cuboid_full_v2_{architecture}_s{args.seed}'
        archive = np.load(phase2 / run_id / 'predictions.npz', allow_pickle=False)
        metadata = json.loads(str(archive['__metadata_json__']))
        key = f'{condition}:{label}'
        if key not in archive:
            raise ValueError(f'Missing frozen prediction {key} in {run_id}')
        return archive[key], metadata

    linear, linear_meta = prediction('linear', 'correct')
    mlp_correct, mlp_meta = prediction('mlp', 'correct')
    mlp_swap, swap_meta = prediction('mlp', 'same_category')
    reconstructions = [
        ('points', 'Original point cloud', target_cloud[::2]),
        ('cuboids', 'Fitted K=3 cuboids', fitted[label]),
        ('cuboids', 'Category template', templates[label]),
        ('cuboids', f'Linear · EEG · seed {args.seed}', linear),
        ('cuboids', f'MLP · correct EEG · seed {args.seed}', mlp_correct),
        ('cuboids', f'MLP · same-category swap · seed {args.seed}', mlp_swap),
    ]
    center = target_points.mean(axis=0)
    radius = float(np.max(np.linalg.norm(target_points - center, axis=1)))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="930" height="650" viewBox="0 0 930 650">',
        '<rect width="930" height="650" fill="#0b1118"/>',
        f'<text x="20" y="35" fill="#e4edf4" font-size="23" font-family="system-ui, sans-serif">Frozen Phase 2 reconstruction comparison · {html.escape(label)}</text>',
        '<text x="20" y="59" fill="#a8bacb" font-size="13" font-family="system-ui, sans-serif">Fixed level side camera, centre, and scale in every panel. Cuboid colors identify components; transparent faces reveal overlap.</text>',
    ]
    for index, (kind, title, geometry) in enumerate(reconstructions):
        column, row_index = index % 3, index // 3
        draw = point_panel_svg(geometry, center, radius, 10 + column * 310, title) if kind == 'points' else cuboid_panel_svg(geometry, center, radius, 10 + column * 310, title)
        svg.append(f'<g transform="translate(0,{82 + row_index * 315})">{draw}</g>')
    svg.append('</svg>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(svg), encoding='utf-8')
    provenance_out.write_text(json.dumps({
        'label': label,
        'selection_rule': 'lexically first held-out object unless --label is explicitly provided',
        'seed': args.seed,
        'camera': {'yaw': .70, 'pitch': 0, 'roll': 0, 'projection': 'orthographic display projection'},
        'scale_reference': 'target point-cloud centre and maximum radius shared across all panels',
        'cuboid_rendering': 'transparent oriented-cuboid meshes only; components use fixed orange, blue, and purple colors',
        'point_cloud_rendering': 'stored RGB colors; deterministic 4,096-point stride sample',
        'sources': {'linear': linear_meta, 'mlp_correct': mlp_meta, 'mlp_same_category': swap_meta},
        'prediction_archives_read_only': True,
    }, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'figure': str(out), 'provenance': str(provenance_out), 'label': label, 'seed': args.seed}))


if __name__ == '__main__':
    main()
