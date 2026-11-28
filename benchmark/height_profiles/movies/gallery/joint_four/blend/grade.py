from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

here=Path(__file__).resolve().parent
prior=runpy.run_path(str(here.parent/'score.py'))
ids,codes,perms=prior['ids'],prior['codes'],prior['perms']
archive=pd.read_csv(here.parent/'surface/costs.csv').set_index(['object','sample'])
plans={}
for cat,g in ids.groupby('category'):
    center=prior['train'][prior['cats']==cat].mean(0)
    ix=g.index
    visual=codes['movie'][ix]-center
    weights={}
    for k in ['eeg','timing']:
        scores=(codes[k][ix]-center)@visual.T
        totals=scores[np.arange(4),perms].sum(1)
        sd=totals.std()
        w=softmax((totals-totals.mean())/sd) if sd else np.full(24,1/24)
        weights[k]=np.stack([np.bincount(perms[:,j],weights=w,minlength=4) for j in range(4)])
        np.testing.assert_allclose(weights[k].sum(0),1)
        np.testing.assert_allclose(weights[k].sum(1),1)
        if k=='eeg':
            hard=prior['joint'](scores)
    plans[cat]=(g.object.tolist(),weights,hard)
records=[]
def collect(cat,obj,sample,names,shapes,target,tree):
    expected,weights,hard=plans[cat]
    assert names==expected
    j=names.index(obj)
    def loss(shape):
        return (tree.query(shape)[0]**2).mean()+(cKDTree(shape).query(target)[0]**2).mean()
    old=archive.loc[obj,sample]
    np.testing.assert_allclose(loss(shapes[hard[j]]),old.eeg,rtol=0,atol=1e-10)
    shapes=np.array(shapes,dtype=float)
    blended={k:loss(np.einsum('i,ijk->jk',w[j],shapes)) for k,w in weights.items()}
    records.append(dict(category=cat,object=obj,sample=sample,**blended,uniform=loss(shapes.mean(0)),
                        unchanged=old.unchanged,hard=old.eeg))
runpy.run_path(str(here.parents[1]/'single_query/run.py'))['main'](inspect_shapes=collect)
rows=pd.DataFrame(records)
assert len(rows)==488 and not rows.duplicated(['object','sample']).any()
draw=np.random.default_rng(291548).integers(61,size=(10000,61))
out={}
for sample,g in rows.groupby('sample'):
    assert g.groupby('category').size().eq(4).all()
    m=g.groupby('category').mean(numeric_only=True)
    def avg(col):
        v=m[col].to_numpy()
        return np.r_[v.mean(),v[draw].mean(1)]
    out[sample]={}
    for ref in ['hard','unchanged','timing','uniform']:
        gain=100*(1-avg('eeg')/avg(ref))
        out[sample][ref]=[gain[0],*np.quantile(gain[1:],[.005,.995])]
rows.to_csv(here/'costs.csv',index=False)
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
