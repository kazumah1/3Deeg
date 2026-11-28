"""Rank sibling meshes by elongation with a category-held-out property map."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runs/diffusion-replication'
PACKED = ROOT / 'data/neuro-3d/packed'


def elongation(points):
    xyz = np.asarray(points[..., :3], dtype=float)
    xyz = xyz - xyz.mean(axis=-2, keepdims=True)
    eig = np.linalg.eigvalsh(xyz.swapaxes(-2,-1) @ xyz)
    assert (eig[..., -2] > 0).all()
    return .5 * np.log(eig[..., -1] / eig[..., -2])


def main():
    with np.load(RUN / 'fit.npz') as f, np.load(RUN / 'query.npz') as q:
        train_names, test_names = f['ids'], q['ids']
        assert len(set(train_names)) == 305 and len(set(test_names)) == 244 and not set(train_names)&set(test_names)
        groups = np.array([s.rsplit('_',1)[0] for s in train_names])
        x = f['video'].astype(float)
        y = elongation(f['points'])
        sources = {k:q[k].astype(float) for k in ('movie','eeg','timing')}
        categories, panels = q['categories'], q['panels']
    for cat in np.unique(groups):
        mask = groups == cat
        assert mask.sum() == 5
        x[mask] -= x[mask].mean(0)
        y[mask] -= y[mask].mean()
    names = json.loads((PACKED/'objects.json').read_text())['objects']
    mesh = np.load(PACKED/'geometry_point_cloud_simple.npy', mmap_mode='r')[np.array([names.index(s) for s in test_names]),:,:3]
    halves = np.array_split(np.random.default_rng(261138).permutation(8192), 2)
    truth = {k:elongation(mesh[:, ix]) for k, ix in [('all',slice(None)),('A',halves[0]),('B',halves[1])]}
    rows = []
    for cat in sorted(set(categories)):
        tr = groups != cat
        assert tr.sum() == 300
        gram = x[tr] @ x[tr].T
        w = x[tr].T @ np.linalg.solve(gram + np.eye(len(gram))*np.diag(gram).mean(), y[tr])
        for panel in ['original','new']:
            a,b = np.flatnonzero((categories == cat)&(panels == panel))
            pred = {k:float((v[a]-v[b]) @ w) for k,v in sources.items()}
            for sample, target in truth.items():
                direction = np.sign(target[a] - target[b])
                rows.append(dict(category=cat, panel=panel, sample=sample, first=str(test_names[a]), second=str(test_names[b]),
                                 target_difference=float(target[a]-target[b]), predictions=pred,
                                 scores={k:float((1+direction*np.sign(v))/2) for k,v in pred.items()}))
    boot = np.random.default_rng(261139).integers(61,size=(10000,61))
    out = {}
    for panel in ['original','new']:
        out[panel] = {}
        for sample in truth:
            matches = [r['scores'] for r in rows if (r['panel'],r['sample']) == (panel,sample)]
            assert len(matches) == 61
            metrics = {k:100*np.array([r[k] for r in matches]) for k in sources}
            metrics['eeg_minus_timing'] = metrics['eeg'] - metrics['timing']
            out[panel][sample] = {k:[v.mean(), *np.quantile(v[boot].mean(1),[.005,.995])] for k,v in metrics.items()}
    out['passed'] = all(out['new']['all'][k][1]>threshold and all(out['new'][s][k][0]>threshold for s in ('A','B'))
                        for k,threshold in [('movie',50),('eeg',50),('eeg_minus_timing',0)])
    (HERE/'pair-scores.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
