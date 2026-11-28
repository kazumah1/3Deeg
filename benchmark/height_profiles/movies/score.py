"""Compare nested silhouette width models and the archived fused visual control."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'benchmark/training_shape_directions'))
from decoder import TrainingShapeBasis


def spans(cloud):
    order=np.argsort(cloud[:,1],kind='stable')
    return np.stack([np.maximum(np.diff(np.quantile(cloud[ix][:,[0,2]],[.05,.95],axis=0),axis=0)[0],1e-6) for ix in np.array_split(order,4)])


def slopes(x,y,categories):
    x=x.copy()
    y=y.copy()
    for c in np.unique(categories):
        ix=categories==c
        x[ix]-=x[ix].mean(0)
        y[ix]-=y[ix].mean(0)
    sd=x.std(0)
    sd[sd<1e-8]=1
    x/=sd
    alpha=(x*x).sum()/len(x)
    return np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@y)/sd[:,None]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--complete-masks-only',action='store_true')
    args=parser.parse_args()
    with np.load(HERE/'measurements.npz') as f:
        names=f['ids'].tolist()
        features=f['features']
        affected={n.rsplit('_',1)[0] for n,areas in zip(names,f['areas'],strict=True) if (areas==0).any()}
    assert len(set(names))==549 and features.shape==(549,10,6) and np.isfinite(features).all()
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as f:
        clouds=f['points']
        fit_ids=f['ids'].tolist()
    cats=np.array([s.rsplit('_',1)[0] for s in fit_ids])
    cost_path=ROOT/'benchmark/diffusion_replication'
    old=pd.read_csv(cost_path/'object-scores.csv').set_index(['object','sample'])
    fused=pd.read_csv(cost_path/'visual-costs.csv').set_index('object')
    data=ROOT/'data/neuro-3d/packed'
    raw=np.load(data/'geometry_point_cloud_simple.npy',mmap_mode='r')
    objects=json.loads((data/'objects.json').read_text())['objects']
    fit_ix=[names.index(n) for n in fit_ids]
    included=~np.isin(cats,list(affected)) if args.complete_masks_only else np.ones(len(cats),dtype=bool)
    y=np.log(np.stack([spans(c) for c in clouds])).reshape(305,8)
    outputs={}
    for key,k in [('local',6),('global',2)]:
        x=features[:,:,:k].reshape(len(names),-1)
        outputs[key]=x@slopes(x[fit_ix][included],y[included],cats[included])
    a=np.random.default_rng(0).choice(8192,2048,replace=False)
    b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    rows=[]
    for cat in sorted(set(cats[included])):
        base=TrainingShapeBasis.fit(clouds[cats==cat][:,a]).average
        center=base[:,[0,2]].mean(0)
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        for panel in ['original','new']:
            siblings=fused[(fused.category==cat)&(fused.arm==panel)].index.tolist()
            assert len(siblings)==2 and not set(siblings)&set(fit_ids)
            for j,n in enumerate(siblings):
                peer=siblings[1-j]
                shapes={'unchanged':base}
                for key,out in outputs.items():
                    delta=np.clip(.5*(out[names.index(n)]-out[names.index(peer)]),-np.log(2),np.log(2)).reshape(4,2)
                    ratios=np.column_stack([np.interp(rank,[.125,.375,.625,.875],delta[:,i]) for i in range(2)])
                    for sign,label in ([(1,key),(-1,'swapped')] if key=='local' else [(1,key)]):
                        s=base.copy()
                        s[:,[0,2]]=center+(base[:,[0,2]]-center)*np.exp(sign*.5*ratios)
                        shapes[label]=s
                t=raw[objects.index(n),:,:3].astype(float)
                t-=t.mean(0)
                t=(t/np.linalg.norm(t,axis=1).max()).astype('float32')
                for sample,ix in [('primary',a),('second',b)]:
                    tree=cKDTree(t[ix])
                    costs={k:(tree.query(s)[0]**2).mean()+(cKDTree(s).query(t[ix])[0]**2).mean() for k,s in shapes.items()}
                    assert abs(old.loc[(n,sample),'average']-costs['unchanged'])<1e-8
                    if sample=='primary':
                        assert abs(fused.loc[n,'average']-costs['unchanged'])<1e-8
                        costs['fusion']=fused.loc[n,'fusion']
                    rows.append(dict(panel=panel,category=cat,object=n,sample=sample,**costs))
    table=pd.DataFrame(rows)
    count=len(set(cats[included]))
    assert len(table)==8*count
    table.to_csv(HERE/('complete-mask-costs.csv' if args.complete_masks_only else 'costs.csv'),index=False)
    out={}
    boot=np.random.default_rng(261144).integers(count,size=(10000,count))
    for (panel,sample),group in table.groupby(['panel','sample']):
        means=group.groupby('category').mean(numeric_only=True)
        x=means.local.to_numpy()
        entry={}
        for k in ['unchanged','swapped','global']+(['fusion'] if sample=='primary' else []):
            y=means[k].to_numpy()
            entry[k]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.005,.995])]
        out.setdefault(panel,{})[sample]=entry
    out['categories']=count
    out['categories_with_missing_views']=sorted(affected)
    out['passed']=all(v[1]>0 for v in out['new']['primary'].values()) and all(v[0]>0 for v in out['new']['second'].values())
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    main()
