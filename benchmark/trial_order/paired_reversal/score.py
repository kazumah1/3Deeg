from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
sys.path.insert(0,str(here.parent/'balanced'))
from score import main as replay, ROOT
rows = []
def collect(category, options, nearest, sign, clock):
    first, second = options[:,0], options[:,3]
    mask = first[:,2] != second[:,2]
    if mask.any():
        early = first[mask,2].astype(bool)
        for arm,select_first in [('earlier',early),('later',~early)]:
            sample = np.where(select_first[:,None],first[mask],second[mask])
            assert (sample[:,2]==(arm=='earlier')).all()
            eeg,schedule = np.sign(sample[:,:2].sum(0))
            rows.append(dict(category=category,order=arm,count=int(mask.sum()),eeg=eeg,schedule=schedule))
replay(collect)
frame = pd.DataFrame(rows)
assert len(frame)==114 and frame['count'].sum()==610
frame.to_csv(here/'decisions.csv',index=False)
costs = pd.read_csv(ROOT/'benchmark/height_profiles/movies/costs.csv').query("panel=='new'")
rng = np.random.default_rng(291539)
draw = rng.integers(57,size=(10000,57))
def avg(x):
    x = np.asarray(x)
    return np.r_[x.mean(),x[draw].mean(1)]
def summary(v):
    return [v[0],*np.quantile(v[1:],[.005,.995])]
result = {}
for arm,group in frame.groupby('order'):
    g = group.set_index('category').sort_index()
    out = {'eeg_correct':float(((1+g.eeg)/2).sum()),'schedule_correct':float(((1+g.schedule)/2).sum())}
    for sample,c in costs.groupby('sample'):
        m = c.groupby('category').mean(numeric_only=True).loc[g.index]
        eeg,sched = [avg(np.where(s>0,m.local,np.where(s<0,m.swapped,m.unchanged))) for s in (g.eeg,g.schedule)]
        out[sample] = {k:summary(100*(1-eeg/base)) for k,base in [('unchanged',avg(m.unchanged)),('schedule',sched)]}
    result[arm] = out
signs = frame.pivot(index='category',columns='order',values='eeg')
result['same_assignment'] = int((signs.earlier==signs.later).sum())
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
