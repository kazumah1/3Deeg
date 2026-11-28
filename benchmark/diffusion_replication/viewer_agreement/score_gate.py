"""Offline, fixed-threshold test of a cross-viewer EEG confidence rule."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
scores = pd.read_csv(HERE.parent / 'object-scores.csv')
with np.load(ROOT / 'runs/eeg-viewer-dependence/contributions.npz') as z:
    viewers, ids, features = z['viewers'], z['keys'], z['query'].astype(float)
    assert features.shape == (10, 244, 1024) and len(set(viewers)) == 10 and len(set(ids)) == 244
    assert (z['mass'] > 0).all() and np.isfinite(features).all()
assert set(ids) == set(scores.object)
groups = scores.query("sample == 'primary'").groupby(['panel','category'])
records = []
for (panel, category), group in groups:
    names = sorted(group.object)
    assert len(names) == 2
    indices = [np.flatnonzero(ids == name).item() for name in names]
    delta = features[:, indices[0]] - features[:, indices[1]]
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    unit = np.divide(delta, length, out=np.zeros_like(delta), where=length > 0)
    cosines = (unit @ unit.T)[np.triu_indices(10, k=1)]
    records.append((panel, category, cosines.mean()))
confidence = pd.DataFrame(records, columns=['panel','category','confidence'])
assert len(confidence)==122
threshold = confidence.query("panel == 'original'").confidence.median()
confidence['edit'] = confidence.confidence > threshold
output = {'threshold': float(threshold), 'panels': {}}
for (panel, sample), group in scores.groupby(['panel','sample']):
    pairs = group.groupby('category')[['eeg','average','eeg_reversed']].mean().join(
        confidence.query('panel == @panel').set_index('category'), validate='one_to_one')
    assert len(pairs) == 61 and not pairs.isna().any().any()
    edit, eeg, avg, rev = (pairs[k].to_numpy() for k in ['edit','eeg','average','eeg_reversed'])
    selected = np.where(edit, eeg, avg)
    def estimates(ix):
        fraction = edit[ix].mean(axis=-1,keepdims=True)
        refs = [avg[ix], eeg[ix], np.where(edit[ix],rev[ix],avg[ix]), fraction*eeg[ix]+(1-fraction)*avg[ix]]
        return np.array([100*(1-selected[ix].mean(axis=-1)/ref.mean(axis=-1)) for ref in refs])
    boot = np.random.default_rng(261137).integers(61,size=(10000,61))
    vals = estimates(np.arange(61))
    ranges = np.quantile(estimates(boot), [.005,.995],axis=1)
    entry = {'pairs_edited':int(edit.sum())}
    for k,v,ci in zip(['unchanged','always_edit','reversed_gate','matched_random'],vals,ranges.T,strict=True):
        entry[k] = [v,*ci]
    output['panels'].setdefault(panel,{})[sample] = entry
new = output['panels']['new']
output['passed'] = all(new['primary'][k][1]>0 and new['second'][k][0]>0 for k in ['unchanged','matched_random','reversed_gate'])
if __name__ == '__main__':
    confidence.to_csv(HERE/'confidence.csv',index=False)
    print(json.dumps(output,indent=2,allow_nan=False))
