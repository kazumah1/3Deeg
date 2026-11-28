from pathlib import Path
import sys
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MOVIE=ROOT/'benchmark/height_profiles/movies'
sys.path.insert(0,str(MOVIE))
from score import slopes,spans,TrainingShapeBasis

def inputs(x):
    n=len(x)
    arms={'aligned':x.reshape(n,-1),'first':x[:,0]}
    for seed in range(291523,291531):
        offsets=np.random.default_rng(seed).integers(10,size=n)
        arms[f'shift_{seed}']=np.stack([np.roll(v,k,axis=0) for v,k in zip(x,offsets)]).reshape(n,-1)
        rng=np.random.default_rng(seed)
        arms[f'interior_{seed}']=np.stack([v[np.r_[0,1+rng.permutation(8),9]] for v in x]).reshape(n,-1)
    return arms

def main(inspect_distances=None):
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(MOVIE/'measurements.npz') as z:
        ids=z['ids'].tolist();x=z['features']
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
        fit_ids=z['ids'];fit=z['points']
    cats=np.array([k.rsplit('_',1)[0] for k in fit_ids])
    train=np.array([ids.index(n) for n in fit_ids])
    y=np.log(np.stack([spans(c) for c in fit])).reshape(305,8)
    arms=inputs(x)
    features=arms['aligned']
    replay=features@slopes(features[train],y,cats)
    packed=ROOT/'data/neuro-3d/packed'
    all_ids=json.loads((packed/'objects.json').read_text())['objects']
    raw=np.load(packed/'geometry_point_cloud_simple.npy',mmap_mode='r')
    a=np.random.default_rng(0).choice(8192,2048,replace=False)
    b=np.random.default_rng(261127).choice(np.setdiff1d(np.arange(8192),a),2048,replace=False)
    ledger=pd.read_csv(MOVIE/'costs.csv')
    primary=ledger.query("sample=='primary'")
    rows=[]
    for cat in sorted(set(cats)):
        keep=cats!=cat
        assert keep.sum()==300
        base=TrainingShapeBasis.fit(fit[~keep][:,a]).average
        mid=base[:,[0,2]].mean(0)
        rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
        pred={key:z@slopes(z[train[keep]],y[keep],cats[keep]) for key,z in arms.items()}
        pred['replay']=replay
        for panel in ['new','original']:
            pair=primary[(primary.category==cat)&(primary.panel==panel)].object.tolist()
            assert len(pair)==2 and not set(pair)&set(fit_ids)
            i,j=[ids.index(k) for k in pair]
            deltas={key:np.clip((z[i]-z[j])/2,-np.log(2),np.log(2)) for key,z in pred.items()}
            deltas.update(unchanged=np.zeros(8),swapped=-deltas['aligned'])
            for side,name in enumerate(pair):
                cloud=raw[all_ids.index(name),:,:3].astype(float)
                cloud-=cloud.mean(0)
                cloud=(cloud/np.linalg.norm(cloud,axis=1).max()).astype('float32')
                targets=[cloud[a],cloud[b]];trees=[cKDTree(t) for t in targets]
                rec=[dict(panel=panel,category=cat,object=name,sample=s) for s in ['primary','second']]
                for key,d in deltas.items():
                    band=np.column_stack([np.interp(rank,[.125,.375,.625,.875],v) for v in d.reshape(4,2).T])
                    surf=base.copy()
                    surf[:,[0,2]]=mid+(surf[:,[0,2]]-mid)*np.exp((.5-side)*band)
                    st=cKDTree(surf)
                    for k,t in enumerate(targets):
                        forward=trees[k].query(surf)[0]
                        backward=st.query(t)[0]
                        rec[k][key]=(forward**2).mean()+(backward**2).mean()
                        if inspect_distances is not None and key in ('aligned','unchanged','swapped'):
                            inspect_distances(panel,cat,name,rec[k]['sample'],key,forward,backward)
                rows.extend(rec)
    df=pd.DataFrame(rows)
    for method in ['shift','interior']:
        df[method]=df.filter(regex='^'+method+'_').mean(axis=1)
    keys=['object','sample']
    ref=ledger.set_index(keys).reindex(df.set_index(keys).index)
    assert len(df)==488 and not df.duplicated(keys).any()
    np.testing.assert_allclose(df[['unchanged','replay']],ref[['unchanged','local']],atol=1e-8,rtol=0)
    df.to_csv(HERE/'costs.csv',index=False)
    boot=np.random.default_rng(291531).integers(61,size=(10000,61))
    result={}
    for (panel,sample),g in df.groupby(['panel','sample']):
        means=g.groupby('category').mean(numeric_only=True)
        u=means.aligned.to_numpy()
        out={}
        for key in ['unchanged','swapped','first','shift','interior']:
            v=means[key].to_numpy()
            out[key]=[100*(1-u.mean()/v.mean()),*np.quantile(100*(1-u[boot].mean(1)/v[boot].mean(1)),[.005,.995])]
        gains=100*(1-u.mean()/means.filter(regex='^shift_').mean(axis=0))
        out['shift_range']=[gains.min(),gains.max()]
        result[panel+'_'+sample]=out
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['new_primary'])
if __name__=='__main__':
    main()
