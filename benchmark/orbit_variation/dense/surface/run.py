"""Compare fixed temporal summaries of the same movies using a shared surface grader."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OPTICAL=ROOT/'benchmark/height_profiles/movies'
from importlib.util import spec_from_file_location, module_from_spec
spec=spec_from_file_location('optical_calibration',OPTICAL/'calibration/run.py')
cal=module_from_spec(spec)
spec.loader.exec_module(cal)

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
        names,clouds=z['ids'],z['points']
    with np.load(HERE.parent/'frames.npz') as z:
        np.testing.assert_array_equal(z['ids'],names)
        x=z['features']
    cats=np.array([n.rsplit('_',1)[0] for n in names])
    groups=np.unique(cats)
    blocks=x.reshape(305,10,4,6).mean(2)
    shifts=[int.from_bytes(hashlib.sha256(n.encode()).digest(),'big')%10 for n in names]
    shifted=np.stack([np.roll(v,k,axis=0) for v,k in zip(blocks,shifts,strict=True)])
    inputs=dict(sparse=x[:,::4].reshape(305,60),dense=blocks.reshape(305,60),first=x[:,0],
                mean=x.mean(1),shifted=shifted.reshape(305,60))
    y=np.log(np.stack([cal.spans(t) for t in clouds])).reshape(305,8)
    indices=np.random.default_rng(261142).permutation(8192)
    refs,targets=indices[:1024],clouds[:,indices[3072:5120]]
    trees=[cKDTree(t) for t in targets]
    rows=[]
    for fold in range(5):
        hold=groups[fold::5]
        q=cal.pairs(cats,hold)
        predictions={k:cal.changes(cal.model_predictions(z,y,cats,np.setdiff1d(groups,hold)),q) for k,z in inputs.items()}
        predictions['swapped']=-predictions['dense']
        predictions['unchanged']=np.zeros_like(predictions['dense'])
        for i,(a,b) in enumerate(q):
            support=np.setdiff1d(np.flatnonzero(cats==cats[a]),[a,b])
            base=cal.TrainingShapeBasis.fit(clouds[support][:,refs]).average
            mid=base[:,[0,2]].mean(0)
            rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
            rec=[dict(category=cats[a],object=names[t],donor=names[d]) for t,d in [(a,b),(b,a)]]
            for label,values in predictions.items():
                widths=np.column_stack([np.interp(rank,[.125,.375,.625,.875],v) for v in values[i].reshape(4,2).T])
                for j,t in enumerate([a,b]):
                    s=base.copy()
                    s[:,[0,2]]=mid+(base[:,[0,2]]-mid)*np.exp((.5-j)*widths)
                    rec[j][label]=(trees[t].query(s)[0]**2).mean()+(cKDTree(s).query(targets[t])[0]**2).mean()
            rows.extend(rec)
    keys=['category','object','donor']
    df=pd.DataFrame(rows).set_index(keys)
    ref=pd.read_csv(OPTICAL/'calibration/costs.csv').set_index(keys).reindex(df.index)
    assert len(df)==1220 and df.index.is_unique
    np.testing.assert_allclose(df[['sparse','unchanged']],ref[['baseline','unchanged']],atol=1e-8,rtol=0)
    df.to_csv(HERE/'costs.csv')
    m=df.groupby(level='category').mean()
    draw=np.random.default_rng(291522).integers(61,size=(10000,61))
    result={}
    for k in ['sparse','unchanged','swapped','first','mean','shifted']:
        u,v=m['dense'].to_numpy(),m[k].to_numpy()
        result[k]=[100*(1-u.mean()/v.mean()),*np.quantile(100*(1-u[draw].mean(1)/v[draw].mean(1)),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
