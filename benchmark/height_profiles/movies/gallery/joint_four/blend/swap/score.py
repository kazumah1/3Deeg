from pathlib import Path
import hashlib
import json
import runpy
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
assert hashlib.sha256((here/'PROTOCOL.md').read_bytes()).hexdigest()==(here/'lock.sha256').read_text().split()[0]
old=pd.read_csv(here.parent/'costs.csv').set_index(['object','sample'])
plans=runpy.run_path(str(here.parent/'grade.py'))['plans']
records=[]
def collect(cat,obj,sample,names,shapes,target,tree):
    expected,w,_=plans[cat]
    assert names==expected
    index=names.index(obj)
    clouds=np.asarray(shapes,dtype=float)
    def cost(weights):
        surface=np.einsum('i,ijk->jk',weights,clouds)
        return (tree.query(surface)[0]**2).mean()+(cKDTree(surface).query(target)[0]**2).mean()
    eeg=np.array([cost(row) for row in w['eeg']])
    schedule=w['timing'][index]
    assert len(np.unique(schedule))==4
    ranked=np.empty(4)
    ranked[np.argsort(schedule)]=np.sort(w['eeg'][index])
    record=old.loc[obj,sample]
    np.testing.assert_allclose([eeg[index],cost(schedule)],[record.eeg,record.timing],atol=1e-10,rtol=0)
    records.append(dict(category=cat,object=obj,sample=sample,own=eeg[index],
                        exchanged=np.delete(eeg,index).mean(),matched_schedule=cost(ranked)))
runpy.run_path(str(here.parents[2]/'single_query/run.py'))['main'](inspect_shapes=collect)
frame=pd.DataFrame(records)
assert len(frame)==488 and not frame.duplicated(['object','sample']).any()
draw=np.random.default_rng(291549).integers(61,size=(10000,61))
result={}
for sample,g in frame.groupby('sample'):
    assert g.groupby('category').size().eq(4).all()
    m=g.groupby('category').mean(numeric_only=True)
    def means(key):
        v=m[key].to_numpy()
        return np.r_[v.mean(),v[draw].mean(1)]
    result[sample]={}
    for ref in ['exchanged','matched_schedule']:
        gain=100*(1-means('own')/means(ref))
        result[sample][ref]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
frame.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
