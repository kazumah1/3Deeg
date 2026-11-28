"""Test one-target EEG selection from candidate movie galleries."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
MOVIES=HERE.parents[1]
ROOT=HERE.parents[4]
sys.path.insert(0,str(MOVIES))
from score import spans,slopes,TrainingShapeBasis


def select(query, gallery, center):
    scores=(gallery-center)@(query-center)
    return np.flatnonzero(scores==scores.max())


def main(inspect_costs=None, inspect_shapes=None):
    run=ROOT/'runs/diffusion-replication'
    with np.load(run/'fit.npz') as f:
        train,fit_ids,fit_movies=f['points'],f['ids'].tolist(),f['video'].astype(float)
    with np.load(run/'query.npz') as q:
        names=q['ids'].tolist()
        panels,cats=q['panels'],q['categories']
        movies,eeg,timing=[q[k].astype(float) for k in ['movie','eeg','timing']]
    fit_cats=np.array([s.rsplit('_',1)[0] for s in fit_ids])
    with np.load(MOVIES/'measurements.npz') as f:
        optical_names=f['ids'].tolist()
        x=f['features'].reshape(len(optical_names),-1)
    slopes_fit=slopes(x[[optical_names.index(n) for n in fit_ids]],np.log(np.stack([spans(c) for c in train])).reshape(305,8),fit_cats)
    optical=x[[optical_names.index(n) for n in names]]@slopes_fit
    packed=ROOT/'data/neuro-3d/packed'
    ids=json.loads((packed/'objects.json').read_text())['objects']
    raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    prior=pd.read_csv(MOVIES/'costs.csv').set_index(['object','sample'])
    a=np.random.default_rng(0).choice(8192,2048,replace=False)
    b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    rows=[]
    for cat in sorted(set(cats)):
        fit=fit_cats==cat
        center=fit_movies[fit].mean(0)
        base=TrainingShapeBasis.fit(train[fit][:,a]).average
        mid=base[:,[0,2]].mean(0)
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        four=np.flatnonzero(cats==cat)
        assert len(four)==4
        galleries = [four] if inspect_costs or inspect_shapes else [four,four[panels[four]=='original'],four[panels[four]=='new']]
        for gallery in galleries:
            proposals=[]
            means=optical[gallery].mean(0)
            for idx in gallery:
                delta=np.clip(optical[idx]-means,-np.log(2),np.log(2)).reshape(4,2)
                bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,j]) for j in range(2)])
                surf=base.copy()
                surf[:,[0,2]]=mid+(base[:,[0,2]]-mid)*np.exp(.5*bands)
                proposals.append(surf)
            for correct,idx in enumerate(gallery):
                pick=select(eeg[idx],movies[gallery],center)
                clock=select(timing[idx],movies[gallery],center)
                np.testing.assert_array_equal(np.sort(len(gallery)-1-select(eeg[idx],movies[gallery][::-1],center)),pick)
                obj=names[idx]
                t=raw[ids.index(obj),:,:3].astype(float)
                t-=t.mean(0); t=(t/np.linalg.norm(t,axis=1).max()).astype('float32')
                for sample,ix in [('primary',a),('second',b)]:
                    tree=cKDTree(t[ix])
                    if inspect_shapes is not None:
                        inspect_shapes(cat, obj, sample, [names[k] for k in gallery], proposals, t[ix], tree)
                        continue
                    costs=np.array([(tree.query(s)[0]**2).mean()+(cKDTree(s).query(t[ix])[0]**2).mean() for s in proposals])
                    ref=prior.loc[obj,sample]
                    if inspect_costs is not None:
                        inspect_costs(cat, obj, sample, [names[k] for k in gallery], costs)
                        continue
                    if len(gallery)==2:
                        np.testing.assert_allclose([costs[correct],costs[1-correct]],[ref.local,ref.swapped],atol=1e-10,rtol=0)
                    rows.append(dict(panel=panels[idx],category=cat,object=obj,size=len(gallery),sample=sample,
                                     accuracy=100*np.mean(pick==correct),eeg=costs[pick].mean(),timing=costs[clock].mean(),
                                     uniform=costs.mean(),unchanged=ref.unchanged,oracle=costs[correct]))
    if inspect_costs is not None or inspect_shapes is not None:
        return
    frame=pd.DataFrame(rows);frame.to_csv(HERE/'costs.csv',index=False)
    result={}
    boot=np.random.default_rng(261147).integers(61,size=(10000,61))
    for (size,panel,sample),g in frame.groupby(['size','panel','sample']):
        assert len(g)==122 and g.object.nunique()==122
        m=g.groupby('category').mean(numeric_only=True)
        acc=m.accuracy.to_numpy()
        stats={'accuracy':[acc.mean(),*np.quantile(acc[boot].mean(1),[.005,.995])]}
        for method,control in [('eeg','unchanged'),('eeg','uniform'),('eeg','timing'),('oracle','unchanged')]:
            x,y=m[method].to_numpy(),m[control].to_numpy()
            stats[method+'_over_'+control]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
        result.setdefault(str(size),{}).setdefault(panel,{})[sample]=stats
    for size,pan in result.items():
        s=pan['new']
        pan['passed']=all(s['primary'][k][1]>v and s['second'][k][0]>v for k,v in [('accuracy',100/int(size)),('eeg_over_unchanged',0),('eeg_over_uniform',0),('eeg_over_timing',0)])
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
