import json
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
scores = pd.read_csv(here.parent/'costs.csv')
assert set(scores['sample'])=={'primary','second'} and not scores.duplicated(['sample','object']).any()
assert scores.groupby('object').category.nunique().eq(1).all()
assign = pd.read_csv(here.parent/'assignments.csv').set_index('category')
assert len(assign)==61 and assign.index.is_unique
draw = np.random.default_rng(291543).integers(61,size=(10000,61))
report = {}
for sample,frame in scores.groupby('sample'):
    categories = frame.sort_values(['category','object']).groupby('category')
    assert categories.size().eq(2).all() and set(categories.groups)==set(assign.index)
    for cat,g in categories:
        assert set(g.object)==set(assign.loc[cat,['first','second']])
    frame = frame.sort_values(['category','object'])
    out = {}
    for ref in ['unchanged','reversed','timing_sign_eeg_size']:
        gains = (frame[ref]-frame.eeg).to_numpy().reshape(61,2)
        assert np.isfinite(gains).all()
        signs = np.where(np.abs(gains)<=1e-12,0,np.sign(gains))
        better = (signs>0).sum(axis=1)
        worse = (signs<0).sum(axis=1)
        counts = {k:int(mask.sum()) for k,mask in [('both_better',better==2),('mixed',(better==1)&(worse==1)),('both_worse',worse==2),('both_tied',(better+worse)==0),('one_tied',(better+worse)==1)]}
        assert sum(counts.values())==61
        lower = gains.min(axis=1)
        out[ref] = dict(**counts,benefiting_objects=int(better.sum()),less_benefited_mean=float(lower.mean()),
                        less_benefited_interval=np.quantile(lower[draw].mean(1),[.005,.995]).tolist())
    report[sample] = out
(here/'results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
