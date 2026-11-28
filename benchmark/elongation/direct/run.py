"""Transfer source-specific elongation heads from the original object panel."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    archive = json.loads((HERE.parent / 'pair-scores.json').read_text())
    with np.load(ROOT / 'runs/diffusion-replication/query.npz') as data:
        ids = data['ids'].tolist()
        assert len(set(ids)) == len(ids) == 244
        codes = {k: data[k].astype(float) for k in ('eeg', 'movie', 'timing')}
        meta = dict(zip(ids, zip(data['panels'], data['categories'], strict=True), strict=True))
    def pairs(panel, sample):
        return sorted([r for r in archive if r['panel'] == panel and r['sample'] == sample],
                      key=lambda r: r['category'])
    train = pairs('original', 'all')
    test = pairs('new', 'all')
    cats = [r['category'] for r in train]
    assert len(set(cats)) == len(cats) == 61 and cats == [r['category'] for r in test]
    used = []
    for r in train + test:
        for field in ('first', 'second'):
            obj = r[field]
            assert meta[obj] == (r['panel'], r['category'])
            used.append(obj)
    assert len(set(used)) == 244
    y = np.array([r['target_difference'] for r in train])
    predictions = {}
    for name, code in codes.items():
        def differences(rows):
            return np.stack([code[ids.index(r['first'])] - code[ids.index(r['second'])] for r in rows])
        fitting, query = differences(train), differences(test)
        pred = []
        for i in range(len(cats)):
            selected = np.arange(len(cats)) != i
            x = fitting[selected]
            gram = x @ x.T
            penalty = np.trace(gram) / len(x)
            assert penalty > 0
            weights = x.T @ np.linalg.solve(gram + penalty * np.eye(len(x)), y[selected])
            pred.append(query[i] @ weights)
        predictions[name] = np.array(pred)
    bootstrap = np.random.default_rng(261140).integers(61, size=(10000,61))
    results = {}
    for sample in ('all', 'A', 'B'):
        evaluation = pairs('new', sample)
        assert [(r['first'],r['second']) for r in evaluation] == [(r['first'],r['second']) for r in test]
        signs = np.sign([r['target_difference'] for r in evaluation])
        metrics = {k:50 * (1 + signs*np.sign(v)) for k,v in predictions.items()}
        metrics['eeg_minus_timing'] = metrics['eeg'] - metrics['timing']
        metrics['eeg_minus_previous'] = metrics['eeg'] - 100*np.array([r['scores']['eeg'] for r in evaluation])
        results[sample] = {k:[v.mean(), *np.quantile(v[bootstrap].mean(1), [.005,.995])] for k,v in metrics.items()}
    results['passed'] = all(results['all'][k][1] > threshold and all(results[s][k][0] > threshold for s in ('A','B'))
                            for k,threshold in [('eeg',50),('eeg_minus_timing',0),('eeg_minus_previous',0)])
    (HERE/'predictions.json').write_text(json.dumps([dict(category=r['category'],first=r['first'],second=r['second'],
        **{k:v[i] for k,v in predictions.items()}) for i,r in enumerate(test)],indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
