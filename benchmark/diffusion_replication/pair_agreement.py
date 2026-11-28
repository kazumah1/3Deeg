"""Replay pair-level agreement between outline and diffusion swap benefits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
visual = pd.read_csv(HERE / 'visual-costs.csv').rename(columns={'arm':'panel'})
scores = pd.read_csv(HERE / 'object-scores.csv').query("sample == 'primary'")
keys = ['panel', 'category', 'object']
joined = scores.merge(visual, on=keys, validate='one_to_one')
assert len(joined) == len(scores) == len(visual) == 244
np.testing.assert_allclose(joined.average_x, joined.average_y, rtol=0, atol=1e-8)
groups = joined.groupby(['panel', 'category'])
assert groups.size().eq(2).all()
output = {}
for panel, frame in groups.mean(numeric_only=True).groupby(level='panel'):
    assert len(frame) == 61
    outline = ((frame.outline_swap - frame.outline) / frame.average_x).to_numpy()
    ix = np.random.default_rng(261136).integers(61, size=(10000,61))
    output[panel] = {}
    for method in ['eeg', 'movie', 'timing']:
        benefit = ((frame[method+'_reversed'] - frame[method]) / frame.average_x).to_numpy()
        ranks = [rankdata(x[ix], axis=1) for x in (outline, benefit)]
        a,b = [x-x.mean(axis=1,keepdims=True) for x in ranks]
        boot = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        assert np.isfinite(boot).all()
        output[panel][method] = dict(rho=np.corrcoef(rankdata(outline),rankdata(benefit))[0,1],
            interval_99=np.quantile(boot,[.005,.995]).tolist(),both_positive=int(((outline>0)&(benefit>0)).sum()),
            outline_positive=int((outline>0).sum()),method_positive=int((benefit>0).sum()))
print(json.dumps(output,indent=2))
