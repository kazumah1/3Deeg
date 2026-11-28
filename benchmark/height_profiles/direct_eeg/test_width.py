"""Cross-category multivariate neural readout with surface-level controls."""
from pathlib import Path
from itertools import combinations
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'movies'))
from score import spans,slopes,TrainingShapeBasis

def bins(x,n):
    return x[:,:,:x.shape[-1]//n*n].reshape(len(x),x.shape[1],n,-1).mean(-1).reshape(len(x),-1)

def gram(features,cats):
    x=features.astype(float)
    # Subtracting the same center from both query siblings cancels in their difference.
    for c in np.unique(cats):
        x[cats==c]-=x[cats==c].mean(0)
    return x@x.T

def forecast(blocks,fit,y):
    k=np.mean([g[:,fit]/g.diagonal()[fit].mean() for g in blocks],axis=0)
    return k@np.linalg.solve(k[fit]+np.eye(fit.sum()),y[fit])

def neural_kernels(ids,cats):
    packed=ROOT/'data/neuro-3d/packed'
    roster=pd.read_csv(ROOT/'runs/repeat-gallery/source-hashes.csv.gz')
    eeg=[];schedule=[]
    pos=np.tile(np.linspace(-1,1,72),24)
    block=np.repeat(np.linspace(-1,1,24),72)
    clock=np.column_stack([pos**i*block**j for i in range(3) for j in range(3)])
    for viewer in [1,2,3,4,5,6,8,10,11,12]:
        with np.load(packed/f'sub{viewer:02d}_eeg.npz') as z:
            labels=z['label']
            np.testing.assert_array_equal(labels,roster[roster.viewer==viewer].sort_values('row').object)
            ix=np.array([np.flatnonzero(labels==n)[:2] for n in ids])
            assert ix.shape==(305,2) and np.unique(ix).size==610
            stat,dyn=z['stat'],z['dyn']
        for stream in [bins(stat[:,:,75:125],5),bins(dyn[:,:,25:125],5),np.column_stack([bins(dyn,20),bins(stat,10)])]:
            eeg.append(gram(stream[ix].mean(1),cats))
        schedule.append(gram(clock[ix].mean(1),cats))
    return eeg,schedule

def main():
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==(HERE/'lock.sha256').read_text().split()[0]
    with np.load(ROOT/'runs/diffusion-replication/fit.npz') as z:
        ids,clouds=z['ids'],z['points']
    cats=np.array([n.rsplit('_',1)[0] for n in ids])
    groups=np.unique(cats)
    movies=HERE.parent/'movies'
    with np.load(movies/'measurements.npz') as z:
        keys=z['ids'].tolist()
        optical=z['features'][[keys.index(k) for k in ids]].reshape(305,-1)
    eeg,schedule=neural_kernels(ids,cats)
    y=np.log(np.stack([spans(c) for c in clouds])).reshape(305,8)
    centered=y.copy()
    for c in groups:
        centered[cats==c]-=centered[cats==c].mean(0)
    order=np.random.default_rng(261142).permutation(8192)
    ref,measure,grade=order[:1024],order[1024:3072],order[3072:5120]
    truth=np.log(np.stack([spans(c[measure]) for c in clouds])).reshape(305,8)
    targets=clouds[:,grade];trees=[cKDTree(t) for t in targets]
    rows=[]
    for fold in range(5):
        hold=groups[fold::5];fit=~np.isin(cats,hold)
        preds={'eeg':forecast(eeg,fit,centered),'schedule':forecast(schedule,fit,centered),
               'movie':optical@slopes(optical[fit],y[fit],cats[fit])}
        for c in hold:
            members=np.flatnonzero(cats==c)
            for a,b in combinations(members,2):
                support=np.setdiff1d(members,[a,b])
                base=TrainingShapeBasis.fit(clouds[support][:,ref]).average
                mid=base[:,[0,2]].mean(0)
                rank=(np.argsort(np.argsort(base[:,1],kind='stable'),kind='stable')+.5)/len(base)
                records=[dict(category=c,object=ids[t],donor=ids[p]) for t,p in [(a,b),(b,a)]]
                ds={k:np.clip((v[a]-v[b])/2,-np.log(2),np.log(2)) for k,v in preds.items()}
                for k,d in dict(**ds,unchanged=np.zeros(8),swapped=-ds['eeg']).items():
                    bands=np.column_stack([np.interp(rank,[.125,.375,.625,.875],v) for v in d.reshape(4,2).T])
                    for j,t in enumerate([a,b]):
                        s=base.copy()
                        s[:,[0,2]]=mid+(s[:,[0,2]]-mid)*np.exp((.5-j)*bands)
                        records[j][k]=(trees[t].query(s)[0]**2).mean()+(cKDTree(s).query(targets[t])[0]**2).mean()
                        if k in preds:
                            records[j][k+'_sign']=.5*(1+(np.sign(d)*np.sign(truth[a]-truth[b])).mean())
                rows.extend(records)
    keys=['category','object','donor']
    df=pd.DataFrame(rows).set_index(keys)
    old=pd.read_csv(movies/'calibration/costs.csv').set_index(keys).reindex(df.index)
    assert len(df)==1220 and df.index.is_unique
    np.testing.assert_allclose(df[['unchanged','movie']],old[['unchanged','baseline']],atol=1e-8,rtol=0)
    df.to_csv(HERE/'costs.csv')
    m=df.groupby(level='category').mean()
    draw=np.random.default_rng(291517).integers(61,size=(10000,61))
    result={}
    for k in ['unchanged','swapped','schedule','movie']:
        x,y=m.eeg.to_numpy(),m[k].to_numpy()
        result['eeg_vs_'+k]=[100*(1-x.mean()/y.mean()),*np.quantile(100*(1-x[draw].mean(1)/y[draw].mean(1)),[.005,.995])]
    for k in preds:
        v=m[k+'_sign'].to_numpy()
        result[k+'_sign']=[v.mean(),*np.quantile(v[draw].mean(1),[.005,.995])]
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
