"""Grade four-way assignments against all candidate surfaces."""
from pathlib import Path
import hashlib
import json
import runpy
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
# Reuse the previously verified assignment function and identical inputs.
prior = runpy.run_path(str(here.parent/'score.py'))
ids, codes = prior['ids'],prior['codes']
picks = {}
for cat,g in ids.groupby('category'):
    ix=g.index
    center=prior['train'][prior['cats']==cat].mean(0)
    visual=codes['movie'][ix]-center
    eeg=(codes['eeg'][ix]-center)@visual.T
    timing=(codes['timing'][ix]-center)@visual.T
    names=g.object.tolist()
    for i,(a,b,c) in enumerate(zip(prior['joint'](eeg),prior['joint'](timing),eeg.argmax(axis=1))):
        picks[names[i]]=(cat,names[a],names[b],names[c])
assert sum(obj==p[1] for obj,p in picks.items())==113
assert sum(obj==p[2] for obj,p in picks.items())==58
folder=here.parents[1]/'single_query'
archive=pd.read_csv(folder/'costs.csv').query('size==4').set_index(['object','sample'])
records=[]
def collect(cat,obj,sample,names,cost):
    category,a,b,c=picks[obj]
    assert category==cat and len(set(names))==4
    old=archive.loc[obj,sample]
    np.testing.assert_allclose([cost[names.index(c)],cost.mean(),cost[names.index(obj)]],
                               [old.eeg,old.uniform,old.oracle],atol=1e-10,rtol=0)
    records.append(dict(category=cat,object=obj,sample=sample,eeg=cost[names.index(a)],
                        schedule=cost[names.index(b)],uniform=cost.mean(),unchanged=old.unchanged,
                        independent=old.eeg))
runpy.run_path(str(folder/'run.py'))['main'](collect)
frame=pd.DataFrame(records)
assert len(frame)==488 and not frame.duplicated(['object','sample']).any()
draw=np.random.default_rng(291547).integers(61,size=(10000,61))
result={}
for sample,g in frame.groupby('sample'):
    assert g.groupby('category').size().eq(4).all()
    m=g.groupby('category').mean(numeric_only=True)
    def means(x):
        v=x.to_numpy()
        return np.r_[v.mean(),v[draw].mean(1)]
    result[sample]={}
    for ref in ['schedule','uniform','unchanged','independent']:
        v=100*(1-means(m.eeg)/means(m[ref]))
        result[sample][ref]=[v[0],*np.quantile(v[1:],[.005,.995])]
frame.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
