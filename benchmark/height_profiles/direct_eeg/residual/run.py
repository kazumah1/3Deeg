"""Estimate neural residuals from category-held-out visual predictions."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from test_width import ROOT, TrainingShapeBasis, forecast, neural_kernels, slopes, spans

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as data:
        ids,clouds=data['ids'],data['points']
    cats=np.array([oid.rsplit('_',1)[0] for oid in ids])
    groups=np.unique(cats)
    with np.load(HERE.parents[1]/'movies/measurements.npz') as data:
        keys=data['ids'].tolist()
        x=data['features'][[keys.index(k) for k in ids]].reshape(len(ids),-1)
    y=np.log(np.stack([spans(cloud) for cloud in clouds])).reshape(len(ids),8)
    eeg,schedule=neural_kernels(ids,cats)
    ix=np.random.default_rng(261142).permutation(8192)
    ref,measurement,grade=ix[:1024],ix[1024:3072],ix[3072:5120]
    truth=np.log(np.stack([spans(cloud[measurement]) for cloud in clouds])).reshape(len(ids),8)
    targets=clouds[:,grade]
    trees=[cKDTree(t) for t in targets]
    rows=[]
    for fold in range(5):
        held=groups[fold::5]
        train=np.setdiff1d(groups,held)
        fit=np.isin(cats,train)
        residual=np.zeros_like(y)
        for inner in range(5):
            valid=np.isin(cats,train[inner::5])
            learn=fit & ~valid
            residual[valid]=y[valid]-x[valid]@slopes(x[learn],y[learn],cats[learn])
        for c in train:
            residual[cats==c]-=residual[cats==c].mean(0)
        movie=x@slopes(x[fit],y[fit],cats[fit])
        correction=forecast(eeg,fit,residual)
        preds=dict(movie=movie,combined=movie+correction,exchanged=movie-correction,
                   schedule=movie+forecast(schedule,fit,residual))
        for c in held:
            members=np.flatnonzero(cats==c)
            for a,b in itertools.combinations(members,2):
                base=TrainingShapeBasis.fit(clouds[np.setdiff1d(members,[a,b])][:,ref]).average
                mid=base[:,[0,2]].mean(0)
                rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
                rec=[dict(category=c,object=ids[t],donor=ids[p]) for t,p in [(a,b),(b,a)]]
                deltas={k:(v[a]-v[b])/2 for k,v in preds.items()}
                deltas['unchanged']=np.zeros(8)
                for k,d in deltas.items():
                    clipped=np.clip(d,-np.log(2),np.log(2)).reshape(4,2)
                    bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],v) for v in clipped.T])
                    for j,t in enumerate([a,b]):
                        s=base.copy()
                        s[:,[0,2]]=mid+(s[:,[0,2]]-mid)*np.exp((.5-j)*bands)
                        rec[j][k]=(trees[t].query(s)[0]**2).mean()+(cKDTree(s).query(targets[t])[0]**2).mean()
                        if k in ['movie','combined']:
                            rec[j][k+'_mse']=np.mean((d-(truth[a]-truth[b])/2)**2)
                rows.extend(rec)
    keys=['category','object','donor']
    df=pd.DataFrame(rows).set_index(keys)
    old=pd.read_csv(HERE.parent/'costs.csv').set_index(keys).reindex(df.index)
    assert len(df)==1220 and df.index.is_unique
    np.testing.assert_allclose(df[['movie','unchanged']],old[['movie','unchanged']],atol=1e-8,rtol=0)
    df.to_csv(HERE/'costs.csv')
    means=df.groupby(level='category').mean()
    boot=np.random.default_rng(291518).integers(61,size=(10000,61))
    result={}
    for k in ['movie','exchanged','schedule','unchanged','movie_mse']:
        u=means['combined_mse' if k=='movie_mse' else 'combined'].to_numpy()
        v=means[k].to_numpy()
        result[k]=[100*(1-u.mean()/v.mean()),*np.quantile(100*(1-u[boot].mean(1)/v[boot].mean(1)),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
